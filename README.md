# Naive Bayes Spam Classifier (From Scratch)

A clean, from-scratch Python implementation of a **Multinomial Naive Bayes** spam classifier with Laplace ($m$-estimate) smoothing and log-probability inference, developed for the *Engineering Probability & Statistics* course at the **University of Tehran**.

## Mathematical Formulation

Given an email represented by its token vector $x = (x_1, x_2, \dots, x_n)$, the MAP decision rule selects the class $\omega \in \{\text{spam}, \text{ham}\}$ that maximizes the log-posterior:

$$\hat{\omega} = \arg\max_{\omega} \left[ \log P(\omega) + \sum_{j=1}^{|V|} c_j \log P(w_j \mid \omega) \right]$$

To prevent numerical underflow and zero-probability issues for unseen tokens, conditional word likelihoods are estimated in log-space using additive smoothing ($\alpha = 1$):

$$P(w_j \mid \omega) = \frac{N_{\omega, j} + \alpha}{N_{\omega} + \alpha |V|}$$

## Dataset & Preprocessing

- **Dataset:** 5,728 labeled emails (`4,360` Ham / `1,368` Spam; $P(\text{spam}) = 0.2388$, $P(\text{ham}) = 0.7612$).
- **Pipeline:** Regex-based punctuation & digit removal, lowercasing, stop-word filtering, and Bag-of-Words vectorization fitted strictly inside each training fold to avoid data leakage.

## Evaluation Results

Evaluated over **10 stratified random 90/10 train-test splits**:

| Metric | Mean | Std. Dev. |
| :--- | :---: | :---: |
| **Accuracy** | **99.25%** | ± 0.27% |
| **Precision** | **98.34%** | ± 1.01% |
| **Recall** | **98.54%** | ± 0.46% |
| **F1-Score** | **98.43%** | ± 0.56% |

## Quick Start

```bash
pip install -r requirements.txt
python spam_classifier.py
