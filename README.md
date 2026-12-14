# Computational Intelligence: neural networks and genetic algorithms for activity recognition

Course project for *Computational Intelligence*, University of Patras (2023). Both parts use the [HAR PUC-Rio wearable accelerometer dataset](https://archive.ics.uci.edu/dataset/273) (four body-worn accelerometers, five posture and movement classes).

| Notebook | Part | What it does |
|---|---|---|
| `askisi1.ipynb` | Part 1: neural networks | Trains feed-forward classifiers in Keras with stratified k-fold cross-validation, and studies the effect of hidden layer size, learning rate, momentum and L2 regularisation |
| `askisi2geneticClass.ipynb` | Part 2: genetic algorithm | Evolves a sensor-reading vector that is maximally similar (cosine) to the mean of one target class ("sitting") and dissimilar to the others, then feeds the best individuals to the trained network to test them |

("askisi" is Greek for "exercise".)

## Running

Requires Python 3, TensorFlow/Keras, scikit-learn, pandas, numpy and matplotlib. Download the dataset and update the `read_csv` path at the top of each notebook.
