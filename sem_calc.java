//byte file import
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
//file io
import java.io.RandomAccessFile;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.io.File;
import java.io.FileNotFoundException;
//collections
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.List;
//scanner
import java.util.Scanner;
//huggingface
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class sem_calc {
    public static String MODEL_DIR = Path.of(System.getProperty("user.home"), ".sem_calc", "qwen2.5-1.5b").toString();

    public static int VOCAB_SIZE = 151936;
    public static int HIDDEN_DIM = 1536;
    public static boolean USE_SENTENCEPIECE = false;

    public static int NUM_ANS = 20;

    public static double[] englishVec;

    public static double[][] embeddingMatrix;
    public static String[] idToToken;
    public static Map<String, Integer> tokenToId;
    public static int maxTokenLen = 0;

    public static void loadModel() throws Exception {
        englishVec = new double[HIDDEN_DIM];
        embeddingMatrix = new double[VOCAB_SIZE][HIDDEN_DIM];
        idToToken = new String[VOCAB_SIZE];
        tokenToId = new HashMap<>(VOCAB_SIZE * 2);
        maxTokenLen = 0;

        // vocab.txt line# = token id
        List<String> lines = Files.readAllLines(Path.of(MODEL_DIR, "vocab.txt"));
        for (int id = 0; id < lines.size(); id++) {
            String tok = lines.get(id);
            idToToken[id] = tok;
            tokenToId.put(tok, id);
            if (tok.length() > maxTokenLen) {
                maxTokenLen = tok.length();
            }
        }

        // embeddings.bin
        try (RandomAccessFile raf = new RandomAccessFile(Path.of(MODEL_DIR, "embeddings.bin").toString(), "r");
                FileChannel ch = raf.getChannel()) {

            FloatBuffer buf = ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size())
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .asFloatBuffer();

            float[] rowBuf = new float[HIDDEN_DIM];
            for (int row = 0; row < VOCAB_SIZE; row++) {
                buf.get(rowBuf);
                double sumSq = 0.0;
                for (int col = 0; col < HIDDEN_DIM; col++) {
                    embeddingMatrix[row][col] = rowBuf[col];
                    sumSq += rowBuf[col] * rowBuf[col];
                }
                double mag = Math.sqrt(sumSq);
                if (mag > 0) {
                    for (int col = 0; col < HIDDEN_DIM; col++) {
                        embeddingMatrix[row][col] /= mag;
                    }
                }
            }
        }
        // english vector
        int engCount = 0;
        for (int id = 256; id < VOCAB_SIZE; id++) {
            String raw = decode(id);
            if (raw.startsWith(" ") && raw.trim().matches("[A-Za-z]{2,15}")) {
                for (int col = 0; col < HIDDEN_DIM; col++) {
                    englishVec[col] += embeddingMatrix[id][col];
                }
                engCount++;
            }
        }
        englishVec = Normalize(englishVec);
        System.out.println("built english vector from " + engCount + " words.");

    }

    // english -----> Token IDs[]
    // space: \u0120 (G) newlines: \u010A (C)
    public static int[] encode(String text) {
        String normalized = USE_SENTENCEPIECE ? text.replace(" ", "\u2581").replace("\n", "<0x0A>")
                : text.replace(" ", "\u0120").replace("\n", "\u010A");

        ArrayList<Integer> ids = new ArrayList<>();// 45454545

        int i = 0;
        while (i < normalized.length()) {
            int end = Math.min(normalized.length(), i + maxTokenLen);
            boolean matched = false;
            while (end > i) {
                Integer id = tokenToId.get(normalized.substring(i, end));
                if (id != null) {
                    ids.add(id);
                    i = end;
                    matched = true;
                    break;
                }
                end--;
            }
            if (!matched) {// skip unknown char
                i++;
            }
        }

        int[] result = new int[ids.size()];
        for (int j = 0; j < ids.size(); j++) {
            result[j] = ids.get(j);
        }
        return result;
    }

    // token ID >> english
    public static String decode(int tokenId) {
        if (tokenId < 0 || tokenId >= idToToken.length || idToToken[tokenId] == null) {
            return "";
        }
        return USE_SENTENCEPIECE ? idToToken[tokenId].replace("\u2581", " ").replace("<0x0A>", "\n")
                : idToToken[tokenId].replace("\u0120", " ").replace("\u010A", "\n");
    }

    // tokenIDs[] >> english
    public static String decode(int[] tokenIds) {
        StringBuilder sb = new StringBuilder();
        for (int id : tokenIds) {
            sb.append(decode(id));
        }
        return sb.toString();
    }

    public static void main(String[] args) throws Exception {
        Scanner sc = new Scanner(System.in);
        System.out.print("Choose model (1 = Qwen2.5-1.5B, 2 = Gemma-3-270m, 3 = Custom): ");
        String modelChoice = sc.nextLine().trim();
        if (modelChoice.equals("2")) {
            // to use gemma edit the following:
            {
                System.out.println("gemma model not avalible");
                System.exit(0);
            }
            MODEL_DIR = "YOUR PATH";
            VOCAB_SIZE = 262144;
            HIDDEN_DIM = 640;
            USE_SENTENCEPIECE = true;
        } else if (modelChoice.equals("3")) {
            System.out.print("Model directory: ");
            MODEL_DIR = sc.nextLine().trim();
            System.out.print("Vocab size: ");
            VOCAB_SIZE = Integer.parseInt(sc.nextLine().trim());
            System.out.print("Hidden dim: ");
            HIDDEN_DIM = Integer.parseInt(sc.nextLine().trim());
            System.out.print("Tokenizer type (1 = Qwen/BPE \\u0120, 2 = Gemma/SentencePiece \\u2581): ");
            USE_SENTENCEPIECE = sc.nextLine().trim().equals("2");
        } else {
            MODEL_DIR = Path.of(System.getProperty("user.home"), ".sem_calc", "qwen2.5-1.5b").toString();
            VOCAB_SIZE = 151936;
            HIDDEN_DIM = 1536;
            USE_SENTENCEPIECE = false;
            ensureModelFiles();
        }

        // load embedding matrix
        loadModel();
        System.out.println("DONE: " + embeddingMatrix.length + " x " + embeddingMatrix[0].length);
        // embeddingMatrix[n] = token #n

        System.out.print("\n1 for calculator, 2 for equation finder: ");
        String run = sc.nextLine();
        while (run.equals("1") || run.equals("2")) {
            if (run.equals("1")) {
                String input = sc.nextLine();
                String[] inputs = input.replaceAll("-", "+-").split("\\+");
                double[][] inputD = new double[inputs.length][HIDDEN_DIM];
                for (int i = 0; i < inputs.length; i++) {
                    inputs[i] = inputs[i].trim();
                    if (inputs[i].isEmpty())
                        continue;
                    if (inputs[i].indexOf("-") == 0) {
                        inputs[i] = inputs[i].substring(1);
                        inputD[i] = neg(PhraseToVector(inputs[i].trim()));
                    } else {
                        inputD[i] = PhraseToVector(inputs[i]);
                    }
                }

                // sum inputD rows into one result vector and print top 10 unique lowercase
                // matches
                double[] result = new double[HIDDEN_DIM];
                for (int i = 0; i < inputD.length; i++) {
                    for (int j = 0; j < HIDDEN_DIM; j++) {
                        result[j] += inputD[i][j];
                    }
                }
                // + english
                for (int j = 0; j < HIDDEN_DIM; j++) {
                    result[j] += 0.25 * englishVec[j];
                }
                double[] finalSims = BlockcosSim(result, embeddingMatrix);

                // collect original input words (lowercased) to exclude them
                List<String> seenWords = new ArrayList<>();
                for (String w : input.toLowerCase().split("[+\\-\\s]+")) {
                    if (!w.isEmpty()) {
                        seenWords.add(w);
                    }
                }

                // preclean all decoded tokens once (trimmed and lowercase)
                String[] cleanTokens = new String[finalSims.length];
                for (int i = 0; i < finalSims.length; i++) {
                    cleanTokens[i] = decode(i).trim().toLowerCase();
                }

                for (int rank = 1; rank <= NUM_ANS; rank++) {
                    int bestId = -1;
                    for (int i = 0; i < finalSims.length; i++) {
                        String word = cleanTokens[i];
                        if (!word.isEmpty() && word.matches("[a-z]{2,}") && !seenWords.contains(word)
                                && (bestId == -1 || finalSims[i] > finalSims[bestId])) {
                            bestId = i;
                        }
                    }
                    seenWords.add(cleanTokens[bestId]);
                    System.out.println(rank + ". " + cleanTokens[bestId] + " (" + finalSims[bestId] + ")");
                }
            } else {
                findEquations(sc.nextLine());
            }
            System.out.print("\n0 to quit, 1 for calculator, 2 for vector search: ");
            run = sc.nextLine();
        }
        sc.close();
    }

    public static double[] Normalize(double[] vector) {
        double[] output = new double[vector.length];
        double sumSquares = 0.0;
        for (double val : vector) {
            sumSquares += val * val;
        }
        double norm = Math.sqrt(sumSquares);
        if (norm == 0.0) {
            return output;
        }
        for (int i = 0; i < vector.length; i++) {
            output[i] = vector[i] / norm;
        }
        return output;
    }

    public static String printVector(double[] vector) {
        String Smatrix = "";
        for (int i = 0; i < vector.length; i++) {
            Smatrix += vector[i];
            Smatrix += "\n";
        }
        return Smatrix;
    }

    public static double StandardDeviation(double[] list) {
        double mean = mean(list);
        double sum = 0;
        for (double I : list) {
            sum += (I - mean) * (I - mean);
        }
        return Math.sqrt(sum / list.length);
    }

    public static double mean(double[] list) {
        double sum = 0;
        for (double I : list) {
            sum += I;
        }
        return sum / list.length;
    }

    // cos similarity
    public static double dotProduct(double[] vector, double[] vector2) {
        double dotProduct = 0;
        for (int i = 0; i < vector.length; i++) {
            dotProduct += vector[i] * vector2[i];
        }
        return dotProduct;
    }

    public static double magnitude(double[] vector) {
        double sum = 0;
        for (double A : vector) {
            sum += A * A;
        }
        return Math.sqrt(sum);
    }

    public static double[] BlockcosSim(double[] vector, double[][] matrix) {
        double[] cosSims = new double[matrix.length];
        double vecMag = magnitude(vector);
        if (vecMag == 0)
            return cosSims;

        for (int i = 0; i < matrix.length; i++) {
            cosSims[i] = dotProduct(vector, matrix[i]) / vecMag;
        }
        return cosSims;
    }

    // words with spaces >> vector
    public static double[] PhraseToVector(String input) {
        String formatted = " " + input.trim();
        int[] index = encode(formatted);
        if (index.length == 0) {
            return new double[HIDDEN_DIM];
        }

        double[] vectorSum = new double[HIDDEN_DIM];
        for (int i = 0; i < HIDDEN_DIM; i++) {
            for (int j = 0; j < index.length; j++) {
                vectorSum[i] += embeddingMatrix[index[j]][i];
            }
        }
        return Normalize(vectorSum);
    }

    public static double[] neg(double[] in) {
        double neg[] = new double[in.length];
        for (int i = 0; i < in.length; i++) {
            neg[i] = -in[i];
        }
        return neg;
    }

    public static void findEquations(String targetWord) {
        String rawInput = targetWord.trim();
        String target = rawInput.toLowerCase();

        // if lowercase splits see if uppercase is better
        String lookupForm = target;
        if (encode(" " + target).length > 1 && rawInput.length() > 1) {
            String cap = rawInput.substring(0, 1).toUpperCase() + rawInput.substring(1).toLowerCase();
            if (encode(" " + cap).length == 1) {
                lookupForm = cap;
            }
        }

        double[] targetVec = PhraseToVector(lookupForm);
        double[] simsToTarget = BlockcosSim(targetVec, embeddingMatrix);

        // 1. Allow capitalized[A-Za-z] AND unduplicating case nonsensitively
        ArrayList<Integer> cleanIds = new ArrayList<>();
        ArrayList<String> seenLower = new ArrayList<>();
        for (int id = 256; id < Math.min(75000, VOCAB_SIZE) && cleanIds.size() < 12000; id++) {
            String raw = decode(id);
            if (!raw.startsWith(" "))
                continue;
            String trimmed = raw.trim();
            if (!trimmed.matches("[A-Za-z]{3,12}"))
                continue;

            String lower = trimmed.toLowerCase();
            if (!seenLower.contains(lower) && !lower.contains(target) && !target.contains(lower)) {
                cleanIds.add(id);
                seenLower.add(lower);
            }
        }

        // Sort cleanIds by cossim to Target
        int n = cleanIds.size();
        int[] sortedIds = new int[n];
        boolean[] taken = new boolean[n];
        for (int p = 0; p < n; p++) {
            int best = -1;
            for (int i = 0; i < n; i++) {
                if (!taken[i] && (best == -1 || simsToTarget[cleanIds.get(i)] > simsToTarget[cleanIds.get(best)])) {
                    best = i;
                }
            }
            taken[best] = true;
            sortedIds[p] = cleanIds.get(best);
        }

        int topPool = Math.min(350, n);

        // top 5 A + B = target
        System.out.println("\nTop Additions for '" + lookupForm + "':");
        List<Integer> usedWords = new ArrayList<>();
        for (int rank = 1; rank <= 5; rank++) {
            double bestScore = -2.0, bestRaw = 0, bestPairCos = 0;
            int bestA = -1, bestB = -1;

            for (int i = 0; i < topPool; i++) {
                int idA = sortedIds[i];
                if (usedWords.contains(idA) || simsToTarget[idA] < 0.14)
                    continue;
                String wA = decode(idA).trim().toLowerCase();

                for (int j = i + 1; j < topPool; j++) {
                    int idB = sortedIds[j];
                    if (usedWords.contains(idB) || simsToTarget[idB] < 0.14)
                        continue;
                    String wB = decode(idB).trim().toLowerCase();
                    int prefixLen = Math.min(4, Math.min(wA.length(), wB.length()));
                    if (wA.startsWith(wB.substring(0, prefixLen)) || wB.startsWith(wA.substring(0, prefixLen)))
                        continue;

                    double dotAB = dotProduct(embeddingMatrix[idA], embeddingMatrix[idB]);
                    if (dotAB >= 0.60)
                        continue;

                    double rawCos = (simsToTarget[idA] + simsToTarget[idB]) / Math.sqrt(2.0 + 2.0 * dotAB);
                    double score = rawCos - 0.25 * Math.max(0, dotAB);
                    if (score > bestScore) {
                        bestScore = score;
                        bestRaw = rawCos;
                        bestA = idA;
                        bestB = idB;
                        bestPairCos = dotAB;
                    }
                }
            }
            if (bestA != -1) {
                usedWords.add(bestA);
                usedWords.add(bestB);
                System.out.printf("%d. %s + %s  (match: %.4f | pair sim: %.3f)%n", rank, decode(bestA).trim(),
                        decode(bestB).trim(), bestRaw, bestPairCos);
            }
        }

        // top 5 A - B = target
        System.out.println("\nTop Subtractions for '" + lookupForm + "':");
        usedWords.clear();
        int subPoolB = Math.min(2500, n);
        for (int rank = 1; rank <= 5; rank++) {
            double bestScore = -2.0, bestRaw = 0, bestPairCos = 0;
            int bestA = -1, bestB = -1;

            for (int i = 0; i < Math.min(150, n); i++) {
                int idA = sortedIds[i];
                if (usedWords.contains(idA))
                    continue;
                String wA = decode(idA).trim().toLowerCase();

                for (int j = 0; j < subPoolB; j++) {
                    int idB = sortedIds[j];
                    if (idA == idB || usedWords.contains(idB))
                        continue;
                    if (simsToTarget[idA] - simsToTarget[idB] < 0.12)
                        continue;

                    String wB = decode(idB).trim().toLowerCase();
                    int prefixLen = Math.min(4, Math.min(wA.length(), wB.length()));
                    if (wA.startsWith(wB.substring(0, prefixLen)) || wB.startsWith(wA.substring(0, prefixLen)))
                        continue;

                    double dotAB = dotProduct(embeddingMatrix[idA], embeddingMatrix[idB]);
                    if (dotAB < 0.20 || dotAB > 0.65)
                        continue;

                    double rawCos = (simsToTarget[idA] - simsToTarget[idB]) / Math.sqrt(2.0 - 2.0 * dotAB);
                    if (rawCos > bestScore) {
                        bestScore = rawCos;
                        bestRaw = rawCos;
                        bestA = idA;
                        bestB = idB;
                        bestPairCos = dotAB;
                    }
                }
            }
            if (bestA != -1) {
                usedWords.add(bestA);
                usedWords.add(bestB);
                System.out.printf("%d. %s - %s  (match: %.4f | pair sim: %.3f)%n", rank, decode(bestA).trim(),
                        decode(bestB).trim(), bestRaw, bestPairCos);
            }
        }

        // top 5 A - B + C = target
        System.out.println("\nTop Analogies (A - B + C) for '" + lookupForm + "':");
        usedWords.clear();
        int analogyAC = Math.min(120, n);
        int analogyB = Math.min(3000, n);
        double[] idealB = new double[HIDDEN_DIM];

        for (int rank = 1; rank <= 5; rank++) {
            double bestScore = -2.0, bestRaw = 0;
            int bestA = -1, bestB = -1, bestC = -1;

            for (int i = 0; i < analogyAC; i++) {
                int idA = sortedIds[i];
                if (usedWords.contains(idA) || simsToTarget[idA] < 0.10)
                    continue;
                String wA = decode(idA).trim().toLowerCase();

                for (int k = i + 1; k < analogyAC; k++) {
                    int idC = sortedIds[k];
                    if (usedWords.contains(idC) || simsToTarget[idC] < 0.10)
                        continue;
                    String wC = decode(idC).trim().toLowerCase();
                    int preAC = Math.min(4, Math.min(wA.length(), wC.length()));
                    if (wA.startsWith(wC.substring(0, preAC)) || wC.startsWith(wA.substring(0, preAC)))
                        continue;

                    double dotAC = dotProduct(embeddingMatrix[idA], embeddingMatrix[idC]);
                    if (dotAC > 0.65)
                        continue;

                    for (int d = 0; d < HIDDEN_DIM; d++) {
                        idealB[d] = embeddingMatrix[idA][d] + embeddingMatrix[idC][d] - targetVec[d];
                    }

                    int candB = -1;
                    double bestAlign = -2.0;
                    for (int j = 0; j < analogyB; j++) {
                        int idB = sortedIds[j];
                        if (idB == idA || idB == idC || usedWords.contains(idB))
                            continue;
                        double align = dotProduct(idealB, embeddingMatrix[idB]);
                        if (align > bestAlign) {
                            bestAlign = align;
                            candB = idB;
                        }
                    }
                    if (candB == -1)
                        continue;

                    String wB = decode(candB).trim().toLowerCase();
                    int preAB = Math.min(4, Math.min(wA.length(), wB.length()));
                    int preBC = Math.min(4, Math.min(wC.length(), wB.length()));
                    if (wA.startsWith(wB.substring(0, preAB)) || wB.startsWith(wA.substring(0, preAB))
                            || wC.startsWith(wB.substring(0, preBC)) || wB.startsWith(wC.substring(0, preBC))) {
                        continue;
                    }

                    double dotAB = dotProduct(embeddingMatrix[idA], embeddingMatrix[candB]);
                    double dotBC = dotProduct(embeddingMatrix[candB], embeddingMatrix[idC]);
                    if (dotAB > 0.65 || dotBC > 0.65)
                        continue;
                    if (dotAB < 0.10 || dotBC < 0.10)
                        continue;

                    double denomSq = 3.0 - 2.0 * dotAB + 2.0 * dotAC - 2.0 * dotBC;
                    if (denomSq <= 0.1)
                        continue;

                    double rawCos = (simsToTarget[idA] - simsToTarget[candB] + simsToTarget[idC]) / Math.sqrt(denomSq);
                    if (rawCos > bestScore) {
                        bestScore = rawCos;
                        bestRaw = rawCos;
                        bestA = idA;
                        bestB = candB;
                        bestC = idC;
                    }
                }
            }
            if (bestA != -1) {
                usedWords.add(bestA);
                usedWords.add(bestB);
                usedWords.add(bestC);
                System.out.printf("%d. %s - %s + %s  (match: %.4f)%n", rank, decode(bestA).trim(), decode(bestB).trim(),
                        decode(bestC).trim(), bestRaw);
            }
        }
    }

    // huggingface
    public static void ensureModelFiles() throws Exception {
        Path dir = Path.of(MODEL_DIR);
        Files.createDirectories(dir);

        Path vocabPath = dir.resolve("vocab.txt");
        Path embPath = dir.resolve("embeddings.bin");
        long expectedEmbBytes = (long) VOCAB_SIZE * HIDDEN_DIM * 4L;

        String baseUrl = "https://huggingface.co/LukeFrazier23/semantic-calculator-embeddings/resolve/main";

        if (!Files.exists(vocabPath) || Files.size(vocabPath) == 0) {
            Files.deleteIfExists(vocabPath);
            downloadFile(baseUrl + "/vocab.txt", vocabPath);
        }
        if (!Files.exists(embPath) || Files.size(embPath) != expectedEmbBytes) {
            Files.deleteIfExists(embPath);
            downloadFile(baseUrl + "/embeddings.bin", embPath);
        }
    }

    private static void downloadFile(String url, Path dest) throws Exception {
        System.out.println("Downloading " + dest.getFileName() + "...");
        HttpClient client = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build();

        Path tempFile = dest.resolveSibling(dest.getFileName() + ".part");
        int maxRetries = 5;

        for (int attempt = 1; attempt <= maxRetries; attempt++) {
            try {
                long existingBytes = Files.exists(tempFile) ? Files.size(tempFile) : 0L;
                HttpRequest.Builder reqBuilder = HttpRequest.newBuilder().uri(URI.create(url));
                if (existingBytes > 0) {
                    reqBuilder.header("Range", "bytes=" + existingBytes + "-");
                }

                HttpResponse<InputStream> response = client.send(
                        reqBuilder.build(), HttpResponse.BodyHandlers.ofInputStream());

                int status = response.statusCode();
                if (status != 200 && status != 206) {
                    throw new RuntimeException("Failed to download " + url + " (HTTP " + status + ")");
                }

                boolean resuming = (status == 206);
                long downloaded = resuming ? existingBytes : 0L;
                long contentLen = response.headers().firstValueAsLong("Content-Length").orElse(-1L);
                long totalBytes = (contentLen > 0) ? (downloaded + contentLen) : -1L;

                java.nio.file.OpenOption[] openOpts = resuming
                        ? new java.nio.file.OpenOption[] {
                                java.nio.file.StandardOpenOption.CREATE,
                                java.nio.file.StandardOpenOption.APPEND }
                        : new java.nio.file.OpenOption[] {
                                java.nio.file.StandardOpenOption.CREATE,
                                java.nio.file.StandardOpenOption.TRUNCATE_EXISTING };

                try (InputStream in = response.body();
                        OutputStream out = Files.newOutputStream(tempFile, openOpts)) {
                    byte[] buffer = new byte[65536];
                    int bytesRead;
                    int lastPercent = -1;

                    while ((bytesRead = in.read(buffer)) != -1) {
                        out.write(buffer, 0, bytesRead);
                        downloaded += bytesRead;
                        if (totalBytes > 0) {
                            int percent = (int) ((downloaded * 100) / totalBytes);
                            if (percent != lastPercent && percent % 10 == 0) {
                                System.out.println("  " + percent + "% (" + (downloaded / 1_048_576) + " MB)");
                                lastPercent = percent;
                            }
                        }
                    }
                }

                Files.move(tempFile, dest, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                System.out.println("Saved " + dest.getFileName());
                return;

            } catch (java.io.IOException e) {
                if (attempt == maxRetries) {
                    throw e;
                }
                System.out.println("Connection dropped, retrying (" + attempt + "/" + maxRetries + ")...");
                Thread.sleep(2000);
            }
        }
    }

}
