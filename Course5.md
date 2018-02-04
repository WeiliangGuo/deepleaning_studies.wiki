# Course 5: Sequence Models 

### 5.1.7 Sampling Novel Sequences
Character level language models are more computationally expensive and harder to train, they are usually used for more specialized cases, like with more specialized vocabulary. They usually handle better unknown words than word level language models.

### 5.1.8 Vanishing Gradients with RNNs
Vanilla RNNs are weak at capturing long-term dependencies because they always suffer from vanishing gradient problems. 

Sometimes they may also suffer from exploding gradient problems. This is easier to spot because the parameters just blow up and you might often see NaNs (Not A Number) meaning numerical overflow, one robust solution is gradient clipping: look at gradient vectors, when they are exceeding some threshold, re-scale some of the gradient vectors.

### 5.1.10 LSTM
LSTM is even more powerful than GRU and more frequently used.

### 5.1.10 BRNN
BRNN is powerful because it uses both previous and future information from a sequence. The con is you can only make predictions after it finished processing the whole sequence.

### 5.2.01 Word Representation
Vocabulary is a set of all distinct words occurred in your corpus. Each word of this vocabulary can then be represented using one-hot vector.
#### --- One-hot vector
You may order all these words from the vocabulary alphabetically. Assume the size of such a vocabulary is 10000, word "awesome" appears in position 475, then "awesome"'s corresponding one-hot vector representations would look like ```[0,0,0,......,1,.....,0,0,0...]```. This vector only takes 1 at position 475, and all 0s otherwise. Its shape is (1, 10000). But in practice the vocabulary is usually very large, which means all words are represented likewise hence there is **huge sparsity** among these vectors. Besides, one-hot vectors are difficult to capture semantic relationships or similarities among words. For example, there are 2 words "man" and "woman", we know they are closely related terms but when we calculate their inner product by multiplying their one-hot vectors, the result is 0. Actually the inner products of all word pairs are 0.
#### --- Word embedding
To overcame above-mentioned problems, we instead use word embeddings to represent words.