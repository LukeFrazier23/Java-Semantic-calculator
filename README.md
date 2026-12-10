# Semantic Calculator

Java program that does vector math with word embeddings extracted from Qwen2.5-1.5B. 
qwen files from huggingface: LukeFrazier23/semantic-calculator-embeddings 

## Run

Make sure you have Java 11 or newer installed, then compile and run with at least 4 GB of heap memory:


Note: Currently only Qwen2.5-1.5B is set up to auto-download—using another model requires supplying your own extracted vocab.txt and embeddings.bin files and entering its dimensions manually.

```bash
javac sem_calc.java
java -Xmx4G sem_calc
