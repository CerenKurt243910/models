## Embeddings
This project uses pretrained GloVe embeddings for Task 4.

- Download the 6B token version from [the official GloVe site](https://nlp.stanford.edu/projects/glove/). 
- If the download link does not work you can also download it from [Kaggle](https://www.kaggle.com/datasets/anmolkumar/glove-embeddings?resource=download&select=glove.6B.50d.txt)
- After unzipping, use the following command to convert the 50-dimensional vector file into word2vec format (required by gensim):  
  ```bash
  python -m gensim.scripts.glove2word2vec --input glove.6B.50d.txt --output glove.6B.50d.word2vec.txt
- Place the converted file in the `Embeddings/` directory (this folder is in `.gitignore` and will not be pushed to GitHub).