# Calibrated topological signatures of representation learning across training checkpoints

Pilot study: do persistent-homology (PH) features of a language model's sentence embeddings track learning dynamics *beyond* what local intrinsic dimension (LID) already shows?

**Setup.** Public Pythia-70M pre-training checkpoints (EleutherAI, Hugging Face Hub) and 600 real, label-balanced movie-review sentences (Rotten Tomatoes; 20 Newsgroups fallback). For every checkpoint and two layers we compute:

- global and local intrinsic dimension (TwoNN);
- Ripser PH (H0/H1) of the PCA-reduced, scale-normalised point cloud;
- a covariance-matched Gaussian null that converts raw H1 persistence into a z-score;
- vertex-matched kNN coherence and H1 Wasserstein drift between consecutive checkpoints;
- linear-probe accuracy (5-fold CV).

Finally, we correlate each descriptor with probe accuracy across checkpoints, with and without regressing out LID.

**Run.** Open `topology_training_dynamics.ipynb` in Google Colab and choose *Runtime > Run all*. Outputs: `results.csv`, `correlations.csv`, `figure_dynamics.png`.

**Status.** Pilot (about a dozen checkpoints, one seed). Planned: more checkpoints and seeds, bootstrap bands, dialogue state tracking, and vertex-matched zigzag persistence across training time.

**Related work this builds on.** Ruppik et al., *Less is More: Local Intrinsic Dimensions of Contextual Language Models* (NeurIPS 2025); Gardinazzi et al., *Persistent Topological Features in Large Language Models* (ICML 2025).
