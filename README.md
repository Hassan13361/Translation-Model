This project is a transaltion model a encoder-decoder transformer
This project takes the dataset from Hugging Face "Helsinki-NLP/opus_books". A dataset from english to italian.
### What our project do
1. Our projects downloads the dataset from Hugging face
2. Creates Tokenizers for the source and target language.
3. Creates the dataset(Bilingual Dataset) and dataloaders.
4. then creates the encoder-decoder transformer following the paper "Attention is all You Need".
5. Then runs a complete training loop to train the model and validation test after each epoch
