# Predicting movie ratings: What models are best? 

## Problem statement

Using a user's previous movie ratings and rating patterns across other users, is it possible to predict how they will rate movies that they haven't seen or rated before, and then use these predictions to generate a list of personalised recommendations? 

This project looks into whether more complex, sophisticated machine learning models perform better than simpler approaches by comparing baseline models, low-rank matrix methods, and a neural network. I wanted to see if increasing model complexity improves both rating prediction accuracy and also the quality of the list of 10 recommended movies.  

This topic interests me because I have always been fascinated by movies. I have taken film classes since high school and love watching movies on the weekends. However, I have found that the way streaming platforms recommend movies can be quite hit or miss. For example, after watching Obsession, one of the movies it recommended was Smile 2, which I could understand given their shared horror elements. Another recommendation, however, was Twilight, which I felt was quite different in terms of its tone, storyline, and genre. Thus, I wanted to find out more about whether recommendation systems understand individual preferences or simply identify broader patterns in viewing behaviour. I also wanted to explore how these systems work and whether more sophisticated machine learning models actually lead to better, more personalised recommendations.

## Dataset 

MovieLens Small from GroupLens (see data/README.md): 100,836 ratings from 610 users on 9,724 movies, rated 0.5 to 5 stars, 1996 to 2018. One observation is one rating by one user of one movie, with a timestamp. Movie titles and genres come from movies.csv. I chose MovieLens (Small version) because it is a widely used benchmark for recommender systems, and it has timestamps that let me predict each user's future ratings from their past ones, while being small enough to train every model on a laptop.

The user by movie matrix is only about 1.75 filled. The median movie has 2 training ratings and the median user has 56, as shown in Figure 0. 
48% of the ratings are 4 or above, which is generous and is the liked threshold. 

In terms of data cleaning, it was relatively straightforward as there were no missing values or duplicate user, movie pairs found, and all ratings were in range. 

![Figure 0: rating distribution](figures/fig0_data_overview.png)

The data split was also done chronologically, within each user. Each user's ratings are sorted by time. The first 80% are training, then 10% validation, and the last 10% test. So every model predicts a user's future ratings from their past ones, which is how a recommender is actually used. Every test user has training history, but 9.4% of test ratings are for movies nobody had rated in the training data (new movies keep arriving). The test ratings are also a bit lower on average than the training ratings (3.46 vs 3.51).

To compare, I also ran everything with a random per-user split, and those results are in results/random_split/ and figures/random_split/.

## Methods 

All models predict a rating between 0.5 and 5.

| Model | Prediction | Motivation |
|---|---|---|
| Global mean | average training rating (3.5) | Provides a simple starting point for evaluating the performance of the other models. |
| User + movie bias | μ + b_user + b_movie, where μ is the global average and the user and movie biases are estimated using regularized residual averages | Accounts for differences in how users tend to rate movies and how movies are rated overall. This was the baseline outlined in my original proposal. |
| Truncated SVD | Bias prediction + best rank-k approximation of the residual matrix, with missing residuals set to 0 | Applies the concepts of low-rank approximation and the Eckart–Young–Mirsky theorem from class to capture underlying patterns in the rating matrix.
| Matrix factorization (MF) | Bias prediction + p_userᵀ q_movie, fitted only on observed ratings with L2 regularization | Learns user and movie embeddings to capture underlying preferences without treating missing ratings as 0.|
| Neural network | Bias prediction + MLP([p_user, q_movie]), with two hidden layers and dropout | Explores whether learning nonlinear interactions between user and movie embeddings improves prediction performance. |

The user + movie bias model is a simple additive linear model that builds on the global average by estimating how much each user and movie deviates from the overall rating. Rather than using raw averages, the biases are calculated using regularized residual averages. For example, the movie bias is calculated by summing the residuals after accounting for the global average and user bias, and dividing by the number of ratings plus the regularization parameter (λ = 2, selected using the validation set). This shrinks the biases toward zero, particularly for users and movies with limited rating histories, to reduce overfitting.

Unlike matrix factorization and the neural network, this baseline does not explicitly model interactions between users and movies. I wanted to investigate whether capturing these additional interactions would improve prediction performance.

In order to make sure the differences could be attributed to the models instead of the differences in the training or evaluation, I kept the following consistent. 
- Data split: I used the same 80-10-10 training, validation, and test split for all five models. The test set was used for the initial comparison and was later reused to evaluate the follow-up experiments and top-10 recommendations. Therefore, the additional findings should be interpreted as exploratory.
- Hyperparameter tuning: I selected each model's hyperparameters through a grid search, choosing the configuration with the lowest validation MSE, in results/tuning_*.csv.
- Training setup: Matrix factorization and the neural network used the same Adam optimizer, with a learning rate of 0.005, batch size of 1,024, form of L2 regularization, and early stopping. Training stopped if validation MSE did not improve for five consecutive epochs.
- Random Starts:  I trained matrix factorization and the neural network using three different random starts and reported the average performance to reduce the influence of random initialization.
- Statistical Reliability: I calculated 95%  confidence intervals over the test ratings and used paired bootstrap comparisons to investigate whether differences in model performance were statistically significant (results/paired_comparisons.csv).

### Chosen hyperparameters for the chronological split

Using the validation results, I selected a regularization parameter of 2 for the user + movie bias model and a rank of 20 for truncated SVD. For matrix factorization, I selected an embedding dimension of 128 and a regularization parameter of 0.1. For the neural network, I selected an embedding dimension of 16, a regularization parameter of 0.01, a dropout rate of 0.5, and two hidden layers with 64 and 32 neurons, respectively.

### Evaluation Metrics

The models were evaluated using 3 metrics
- Mean Squared Error (MSE): Measures the average squared difference between predicted and actual ratings on the test set.
- Accuracy: Measures how accurately the model predicts whether a user will like a movie, where a liked movie is defined as one rated 4 stars or higher. The reference accuracy is 0.527, which is achieved by always predicting that a user will rate a movie below 4 stars.
- Area Under the ROC Curve (AUC): I included this metric because accuracy depends on the chosen classification threshold of 4 stars. AUC instead evaluates how well the model ranks liked movies above movies rated below 4 stars, regardless of the prediction threshold. I thought this was particularly relevant given that recommendation systems rely on ranking movies rather than simply predicting their exact ratings.

## Results (chronological split)

| Model | Test MSE | Accuracy (4+) | AUC |
|---|---|---|---|
| Global mean | 1.157 | 0.527 | 0.500 |
| User + movie bias | 0.810 | 0.630 | 0.762 |
| Truncated SVD (k=20) | **0.802** | **0.634** | 0.765 |
| Matrix factorization (k=128) | 0.810 | 0.631 | **0.773** |
| Neural network (k=16) | 0.806 | 0.630 | 0.766 |

![Figure 3: Model comparison](figures/fig3_model_comparison.png)

**1. The bias baseline accounted for most of the improvement.** Adding user and movie biases reduced MSE by 30%, while the best-performing model improved upon it by only an additional 1%.

**2. Increasing model complexity provided limited improvements.** Truncated SVD achieved the lowest MSE (0.802), with a small but statistically significant improvement over the bias baseline (paired Confidence Interval [−0.011, −0.005]). The neural network and matrix factorization performed similarly to the baseline.

**3. Matrix factorization achieved the highest AUC.** Although it did not improve MSE, it performed best at ranking liked movies above those rated below 4 stars.

**4. Accuracy was similar across the models.** All models except the global mean achieved approximately 63% accuracy, with relatively high precision (0.80 to 0.82) but low recall (0.29).

**5. Regularization helped prevent overfitting (Figure 1)** With weak regularization (λ = 0.01), training error approached zero while validation error increased. With stronger regularization (λ = 0.1), validation MSE remained between 0.78 and 0.81.

![Figure 1: MSE vs latent factors](figures/fig1_mse_vs_latent_factors.png)

**6. The embeddings captured some genre-related patterns (Figure 2).** Despite not receiving genre information, matrix factorization partially separated Children's and Horror movies after PCA. The first two principal components explained 15% of the variance.

![Figure 2: Movie embeddings (PCA)](figures/fig2_movie_embeddings_pca.png)

**7.Users with fewer ratings were harder to predict (Figure 4).** Users with fewer than 30 training ratings had an MSE of approximately 1.0, compared to 0.77–0.79 for users with 300+ ratings.

![Figure 4: Error by user activity](figures/fig4_error_by_user_activity.png)

## Random vs Chronological Split (Figure 6)

| Model | Random split MSE | Chronological MSE |
|---|---|---|
| Global mean | 1.097 | 1.157 |
| User + movie bias | 0.739 | 0.810 |
| Truncated SVD | 0.728 | 0.802 |
| Matrix factorization | **0.720** | 0.810 |
| Neural network | 0.733 | 0.806 |

![Figure 6: Split comparison](figures/fig6_split_comparison.png)

Every model performed worse under the chronological split. The matrix factorization performed the best under the random split, but the advantage it had over the bias baseline went away when predicting future ratings. 

A random split allows models to learn from a user's later ratings when predicting earlier ones, which is less representative of real-world recommendations. Also, a proportion of test ratings involving movies with no training ratings increased from 3.9% to 9.4%, and user preferences may have changed over time. Therefore, the choice of data split can impact conclusions about model performance.

## Follow-up: can neural networks do better? (Figure 5) 

Due to the small improvements from the original neural network, I explored 2 approaches: 
1. Wider hyperparameter tuning:  I tested 30 configurations, varying learning rate, embedding size, L2 regularization, dropout, hidden layers, and weight decay.
2. Genre features: I mapped each movie's multi-hot genre vector to an embedding and incorporated it into the movie embedding, along with a genre bias. This allows the model to learn from movies with similar genres.

I also incorporated genre features into matrix factorization and tuned its hyperparameters.

![Figure 5: NN follow-up](figures/fig5_nn_followup.png)

| Model | Chosen settings | Test MSE | Accuracy | AUC |
|---|---|---|---|---|
| NN (original) | k=16, λ=0.01, dropout 0.5, layers 64-32 | 0.806 | 0.630 | 0.766 |
| NN, wider tuning | k=64, λ=0.03, no dropout, layers 256-128-64, weight decay 0.01 | 0.811 | 0.630 | 0.764 |
| **NN + genres, wider tuning** | same as the row above | **0.789** | **0.646** | 0.771 |
| MF (original) | k=128, λ=0.1 | 0.810 | 0.631 | **0.773** |
| MF + genres | k=64, λ=0.1 | 0.794 | 0.638 | 0.772 |

**- Wider tuning didn't help performance.** Despite increasing model complexity, the neural network's MSE increased from 0.806 to 0.811.
**- Genre information improved both models.** NN + genres achieved the lowest MSE (0.789), although its improvement over MF + genres was not statistically significant. 
**- Genres were particularly helpful for movies with no training ratings.** MSE was 1.15 for MF, 1.02 for the original NN, and 0.94 for NN + genres. However, Matrix Factorization performed best for movies with 20+ training ratings.

There were similar observed patterns under the random split, where MF + genres achieved the lowest MSE (0.709). Incorporating additional information was more beneficial than increasing model complexity.

## Follow-up 2: deeper neural network (Figure 8)

My original neural network was relatively small, so I wanted to see if increasing its depth would improve its performance. 

I tested 24 configurations with four to five hidden layers, varying layer sizes, batch normalization, dropout, and weight decay (src/deep_nn.py).

Both versions, with and without genres, selected the same architecture: four hidden layers (1024-512-256-128), dropout of 0.5, and no batch normalization. This resulted in nearly 200 times as many MLP weights as the original network.

![Figure 8: Deep NN](figures/fig8_deep_nn.png)

| Model | MLP weights | Test MSE | Accuracy | AUC | Top-10 hit rate (with popularity) |
|---|---|---|---|---|---|
| NN (original) | 4,225 | 0.806 | 0.630 | 0.766 | 21.4% |
| Deep NN | 821,249 | 0.814 | 0.622 | 0.765 | 20.9% |
| NN + genres (follow-up 1) | 74,241 | 0.789 | 0.646 | 0.771 | 21.6% |
| Deep NN + genres | 821,249 | 0.791 | 0.628 | 0.772 | 20.2% |
| Matrix factorization | – | 0.810 | 0.631 | 0.773 | 25.8% |
| MF + genres | – | 0.794 | 0.638 | 0.772 | 22.1% |

**- Increasing network depth did not improve prediction performance.** Without genres, MSE increased from 0.806 to 0.814. With genres, the difference was not statistically significant.
**- Batch normalization did not improve performance.** Validation MSE was lower without batch normalization, with and without genres.
**- Increasing complexity did not improve recommendations.** After combining predictions with popularity, the deeper networks achieved hit rates of approximately 20-21%, compared to 25.8% for MF.
**-Overfitting is a possible explanation.** With around 80,000 training ratings, the additional parameters may have made the deeper models more susceptible to overfitting.

## From predicted ratings to recommendations (Figure 7) 

I ranked movies that each user had not rated in the training or validation sets and selected the top 10. I then compared these recommendations with movies the user subsequently rated 4 stars or higher.

The main metric, Hit Rate@10, measures the percentage of eligible users (565) whose recommendations included at least one such movie. Additional metrics, including precision, recall, and NDCG@10, are available in results/topn_results.csv.

![Figure 7: Top-10 recommendations](figures/fig7_top10_recommendations.png)

| Method | Hit rate@10 | Precision@10 | Different movies recommended |
|---|---|---|---|
| Most popular (no personalization) | 19.1% | 0.027 | 109 |
| User + movie bias, ranked by predicted rating | 3.5% | 0.004 | 128 |
| NN + genres, ranked by predicted rating | 0.5% | 0.001 | 231 |
| Matrix factorization, ranked by predicted rating | 11.9% | 0.013 | 906 |
| MF, only movies with 20+ ratings | 17.9% | 0.023 | 440 |
| **MF + popularity (α = 0.5)** | **25.8%** | **0.039** | 148 |

**- Better rating predictions did not mean better recommendations.** NN + genres achieved the lowest MSE but also the lowest hit rate (0.5%) when ranked by predicted ratings alone.
**- Popularity outperformed personalized rating predictions.** Recommending the most popular movies achieved a hit rate of 19.1%, suggesting that user preferences are not the only factor influencing movie choices.
**-Combining personalization with popularity achieved the highest hit rate.** I used the score: predicted rating + α · log(1 + number of training ratings). With α = 0.5, selected on the validation set, MF achieved a hit rate of 25.8%. 
**-The data split affected recommendation performance.** Under the random split, popularity alone achieved 40.6%, while MF + popularity achieved 44.9%.
**-There was a trade-off between hit rate and recommendation variety.** Adding popularity to MF reduced the number of distinct movies recommended across users from 906 to 148.

Example recommendations are available in results/example_recommendations.md. To generate recommendations for a specific user, run python recommend_for_user.py --user 414.

For example, user 414's top-10 recommendations included Inception, Seven Samurai, Slumdog Millionaire, Interstellar, and Old Boy, all of which the user then rated 4 stars or higher.

## Conclusion

Going into this project, I expected that more sophisticated machine learning models, particularly neural networks, would be better at predicting movie ratings. However, I found that simple user and movie biases accounted for most of the improvement in prediction accuracy, and the benefits of more complex models became even smaller when predicting future ratings. Adding genre information was also more beneficial than simply increasing model complexity, especially for movies with limited rating histories.

What I found most interesting was that the model that was best at predicting ratings was actually the worst at generating top-10 recommendations. Combining personalized rating predictions with movie popularity achieved the highest hit rate, although this came at the cost of recommending a less diverse set of movies.

Even when I substantially increased the depth and number of parameters in the neural network, prediction performance did not improve, further suggesting that meaningful features were more valuable than additional model complexity for this dataset.

Back to my original motivation, this helped me better understand why movie recommendations on streaming platforms can be so hit or miss. Predicting how much someone would enjoy a movie is different from predicting whether they would actually choose to watch it. Overall, this project showed me that building a better recommendation system is not necessarily about using the most complex model, but rather understanding the data, incorporating meaningful features, and choosing evaluation metrics that reflect what we are actually trying to achieve.

## Limitations

- This was one dataset of 610 users. Neural models may do better on MovieLens 1M/25M, the larger dataset.
- The chronological split is per user, so one user's test ratings can be earlier in
  calendar time than another user's training ratings.
- Top-10 evaluation can only reward movies the user happened to rate; a good recommendation
  they never rated counts as a miss.

## Figures

- `figures/fig0_data_overview.png`: rating distribution and sparsity
- `figures/fig1_mse_vs_latent_factors.png`: train/validation MSE vs number of factors
- `figures/fig2_movie_embeddings_pca.png`: PCA of movie embeddings, colored by genre
- `figures/fig3_model_comparison.png`: test MSE, accuracy and AUC for all models
- `figures/fig4_error_by_user_activity.png`: error by how many ratings a user has
- `figures/fig5_nn_followup.png`: follow-up, improved neural networks vs MF
- `figures/fig6_split_comparison.png`: random vs chronological split
- `figures/fig7_top10_recommendations.png`: top-10 lists, hit rate and variety
- `figures/fig8_deep_nn.png`: follow-up 2, deeper neural networks
- `figures/fig_extra_svd_rank.png`: truncated SVD validation MSE vs rank
- `figures/random_split/`: the same figures for the random split


## How to reproduce

```bash
pip install -r requirements.txt
python main.py
```

Downloads the data (see `data/README.md`), runs the chronological split (main results) and the
random split (comparison), and writes every table to `results/` and every figure to
`figures/`. Takes about an hour on a laptop CPU (the deep-network search is about 35 minutes of that). Seeds are fixed. To run one split:
`python main.py --split time`.

To get recommendations for one user (after `main.py` has run once):

```bash
python recommend_for_user.py --user 414
```
