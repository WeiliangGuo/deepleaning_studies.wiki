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