# TP3 — Bayesian Classification & DiffWave

> **Assignment:** `docs/Eval Bayeyian classif diffwave.pdf` (5 scanned pages, handwritten, in French)
> **Supplied files:** `classifieur_3D_Bayesian.m`, `dec2bit.m`
> **Practical work environment:** GNU Octave (for Part 1)

---

## Table of contents

1. [Big picture](#1-big-picture)
2. [Part 1 — Bayesian deconvolution](#part-1--bayesian-deconvolution)
   - [1.1 The transmission problem](#11-the-transmission-problem)
   - [1.2 Points, classes, and plots](#12-points-classes-and-plots)
   - [1.3 Parameters](#13-parameters)
   - [1.4 The tasks, step by step](#14-the-tasks-step-by-step)
3. [What the supplied `.m` files contain](#2-what-the-supplied-m-files-contain)
4. [Part 2 — DiffWave](#part-2--diffwave)
5. [Our work plan](#3-our-work-plan)

---

## 1. Big picture

This TP has **two independent parts**:

| Part | Topic | Tool |
|:----:|-------|------|
| **1** | Recover binary symbols distorted by a channel, using Bayesian classification, and compare methods | Octave |
| **2** | Understand the DiffWave neural network and test a pretrained model on audio | Report / Python |

Part 1 is the "classical signal processing" part: probabilities, geometry, filters.
Part 2 is a "deep learning study": architecture, diffusion, experiments.

---

# Part 1 — Bayesian deconvolution

## 1.1 The transmission problem

We transmit a random sequence of **±1 symbols**:

$$
d(n) \in \{-1,\;+1\}, \qquad n = 1,\dots,N
$$

This is the **reference signal** (the message we want to recover).

It does **not** arrive intact at the receiver. The channel mixes each symbol with the previous ones, and noise is added. For a channel with two coefficients $c = [1,\;0.5]$:

$$
x(n) = d(n) + 0.5\,d(n-1) + v(n)
$$

In words:

> What we receive = **current symbol + half of the previous symbol + noise**.

The general model with $M$ channel coefficients is:

$$
x(n) = \sum_{i=0}^{M-1} c(i)\, d(n-i) + v(n)
           = \underline{c}^{\,T}\,\underline{D}(n) + v(n)
$$

where:

- $\underline{c} = [c(0), c(1), \dots, c(M-1)]^T$ — the channel impulse response;
- $\underline{D}(n) = [d(n), d(n-1), \dots, d(n-M+1)]^T$ — the last $M$ transmitted symbols;
- $v(n) \sim \mathcal{N}(0, \sigma_v^2)$ — additive white Gaussian noise.

**Our job:** from the received samples $x(n)$, guess whether the original current symbol $d(n)$ was $+1$ or $-1$. This is **deconvolution** (or **equalisation**).

Since we generated $d(n)$ ourselves, we know the correct answers, so we can **count our mistakes** and measure performance.

---

## 1.2 Points, classes, and plots

Instead of looking at a single received value, we group **$P$ consecutive received samples** into one vector:

$$
\underline{x}(n) =
\begin{bmatrix}
x(n)\\
x(n-1)\\
\vdots\\
x(n-P+1)
\end{bmatrix}
$$

This is the **observation vector** (*vecteur régresseur*).

- With $P = 2$: each observation is a **point in a 2D plane**.
- With $P = 3$: each observation is a **point in 3D space**.

Each point belongs to one of two **classes**, depending on the true transmitted symbol:

| Class | Meaning | Display |
|:-----:|---------|:-------:|
| $E^+$ | $d(n) = +1$ | `+` (or black `o` in the supplied code) |
| $E^-$ | $d(n) = -1$ | `o` (or red `*` in the supplied code) |

The whole problem becomes geometric:

> **Can we tell a point's class from its position in space?**

---

## 1.3 Parameters

| Symbol | Name | Simple meaning |
|:------:|------|----------------|
| $\underline{c}$ | Channel coefficients | How symbols get mixed during transmission |
| $M$ | Channel length | Number of coefficients = channel memory |
| $P$ | Observation dimension | How many received samples we use per decision |
| $N$ | Number of symbols | Length of the simulation |
| $\sigma_v^2$ | Noise variance | How strong the noise is |
| $CC$ | Convolution matrix | Matrix form of the channel |

> ⚠️ **$M$ and $P$ are different!**
> $M$ describes the **channel**; $P$ describes the **size of the observation vector**.

---

## 1.4 The tasks, step by step

### Task A — Find the noiseless class points

Start with the simplest case:

$$
M = 2, \qquad P = 2, \qquad \underline{c} = [1,\;0.5]
$$

1. Build the **convolution matrix** $CC$ so that:

   $$
   \underline{x}(n) = CC \cdot \underline{D}_N(n) + \underline{v}(n)
   $$

   For $M = 2$, $P = 2$:

   $$
   CC =
   \begin{bmatrix}
   c(0) & c(1)\\
   0    & c(0)
   \end{bmatrix}
   =
   \begin{bmatrix}
   1 & 0.5\\
   0 & 1
   \end{bmatrix}
   $$

2. Enumerate **all possible transmitted symbol combinations** (this is where `dec2bit.m` helps).
3. Compute the corresponding **noiseless observation vectors** for each class:

   $$
   \underline{x}^+ = CC \cdot \underline{D}^+, \qquad
   \underline{x}^- = CC \cdot \underline{D}^-
   $$

4. Plot the points of $E^+$ and $E^-$ with **different markers**.

**Interpretation:** the noiseless points are the **reference locations**. Real noisy observations will scatter around them.

---

### Task B — Add noise and observe the clouds

1. Generate a long random sequence $d(n)$ ($N$ symbols).
2. Pass it through the channel and add noise.
3. Overlay the **noisy observations** on the noiseless reference points, using different colours.
4. Try several values of $\sigma_v^2$ and observe:
   - When are the classes **clearly separated**?
   - When do the clouds **overlap**?
   - Is the separation **linear** (a straight line) or not?

This is the study of **linear separability** (*séparabilité linéaire*).

---

### Task C — Bayesian probabilities and MAP decision

For each observation $\underline{x}(n)$, compute the two probabilities:

$$
P_+ = \Pr\{\underline{x}(n) \in E^+\}, \qquad
P_- = \Pr\{\underline{x}(n) \in E^-\}
$$

The probability vector is:

$$
\underline{P}(n) =
\begin{bmatrix}
P_+(n)\\
P_-(n)
\end{bmatrix}
$$

Then apply the **MAP rule** (*Maximum A Posteriori*):

$$
\hat{d}_{MAP}(n) =
\begin{cases}
+1 & \text{if } P_+(n) > P_-(n)\\
-1 & \text{if } P_+(n) < P_-(n)
\end{cases}
$$

**Intuition:** the classifier checks how well the observation matches **every** reference point of each class, and picks the class with the strongest overall match. It does not just look at the nearest point.

---

### Task D — Compute the error rate (TEB)

The **binary error rate** (*taux d'erreur binaire*) is simply:

$$
\mathrm{TEB} = \frac{\text{number of wrong decisions}}{N}
$$

with

$$
\text{error}(n) =
\begin{cases}
1 & \text{if } \hat{d}_{MAP}(n) \neq d(n)\\
0 & \text{otherwise}
\end{cases}
$$

**Example:** 20 errors out of 1000 symbols → TEB = 2%.

---

### Task E — Draw the Bayesian decision boundary

The **decision boundary** is the set of points where both classes are equally likely:

$$
\partial E = \left\{ \underline{x} \;\middle|\; P_+(\underline{x}) = P_-(\underline{x}) \right\}
$$

Since exact equality is numerically impossible, we display points where:

$$
\left| P_+(\underline{x}) - P_-(\underline{x}) \right| < \varepsilon
$$

with a suitably chosen tolerance $\varepsilon$.

**How:** scan a grid of points around the two classes, compute the probabilities at each point, and keep those close to equality.

In 2D, this boundary can be a **curve**, not necessarily a straight line.

---

### Task F — Compare with the Wiener filter

The **Wiener filter** produces an estimate by a weighted sum of the received samples:

$$
y(n) = \underline{w}_{opt}^{\,T}\,\underline{x}(n)
$$

Its optimal coefficients (as seen in the course/TD) are:

$$
\underline{w}_{opt} = \left(CC\,CC^T + \sigma_v^2 I\right)^{-1} \underline{c}_{inter}
$$

The decision is the **sign** of the output:

$$
\hat{d}(n) = \operatorname{sign}\big(y(n)\big)
$$

Its decision boundary is the **hyperplane**:

$$
HP_{wiener} = \left\{ \underline{x} \;\middle|\; \underline{w}_{opt}^{\,T}\underline{x} = 0 \right\}
$$

- In 2D: a **straight line**.
- In 3D: a **plane**.

**Then compare:**
- Wiener and Bayesian boundary shapes.
- Their TEB as $\sigma_v^2$ varies.

> **Key idea:** Wiener minimises the **mean squared error** of the reconstructed signal, while MAP minimises the **classification error**. These are different objectives — so Wiener is not guaranteed to be the best classifier.

---

### Task G — Propose a better linear separator

For a noise level where the classes are **linearly separable**, the teacher asks us to propose a method that finds a **better separating hyperplane than Wiener's**.

- The method should come from **our own reasoning** (geometry, margins, etc.).
- We must implement it and compare its TEB with the other two methods.
- The teacher suggests thinking **geometrically**, e.g. quantifying the **degree of linear separability**.

---

### Task H — Vary the channel and compare everything

1. Change the channel coefficients $\underline{c}$ and observe:
   - the new positions of the classes;
   - the new degree of linear separability;
   - the resulting Bayesian performance.
2. Plot **TEB vs RSB** (signal-to-noise ratio), defined by:

   $$
   \mathrm{RSB} = 10 \log_{10}\!\left(\frac{\underline{c}^{\,T} R_d\, \underline{c}}{\sigma_v^2}\right)
   $$

   where $R_d$ is the autocorrelation matrix of the symbol sequence.

3. Compare three curves:
   - **Bayesian classifier**
   - **Wiener filter**
   - **our proposed separator**

4. **Extend to $M = 3$** (three channel coefficients, 3D observations).
5. For $M > 3$, use a **dimensionality reduction** tool such as **t-SNE** to visualise the classes.

---

## 2. What the supplied `.m` files contain

### `classifieur_3D_Bayesian.m`

A **starting example**, not a complete solution. It contains:

| Section | What it does |
|---------|--------------|
| Lines 8–13 | Parameters: $c$, $\sigma_v^2$, $N$, $P$, `cas` switch |
| Lines 20–25 | Generates symbols $d(n)$ and received signal $x(n)$ |
| Lines 29–33 | Computes the Wiener filter $w_{opt}$ |
| Lines 41–57 | Filters the signal and plots 3D observations |
| Lines 62–75 | Plots the Wiener decision surface (`cas = 1`) |
| Lines 77–119 | Bayesian classifier (`cas = 2`) |

**Limitations to fix:**

- Built for **$M = 3$, $P = 3$**, while the assignment starts at **$M = 2$, $P = 2$**.
- Some dimensions are **hard-coded**.
- The Bayesian loop has a `pause` after **every** symbol (impractical for $N = 10^4$).
- The Wiener part is for **deconvolution**, not yet adapted for fair comparison.
- The decision-boundary display and TEB computation are **missing**.

### `dec2bit.m`

A small helper that converts an integer into its binary digits.

**Purpose here:** enumerate **all possible transmitted symbol combinations** — exactly what Task A needs.

It is not a classifier; it is just a counting/enumeration tool.

---

# Part 2 — DiffWave

This part is **separate from Octave** and covers the deep-learning model **DiffWave**.

## 2.1 Identify DiffWave and its applications

- What kind of model is DiffWave?
- What applications is it designed for?
- For each application: **what is the input and what is the output?**

## 2.2 Explain the learning approach

- Explain **diffusion** and **conditioning**, with diagrams and equations.
- What is the difference from **vocoders such as WaveNet**?

A simple intuition:

> A diffusion model learns to **reverse a gradual noising process**. During generation, it starts from pure noise and progressively produces an audio waveform, possibly guided by a condition such as a mel-spectrogram.

## 2.3 Present the architecture

- Describe each **module**: structure, inputs/outputs, role.
- Pay special attention to the **residual block based on dilated convolutions**.

## 2.4 Training criterion, latency, memory

- What **loss function** is used for training?
- Discuss **latency** and **memory usage** of DiffWave.

## 2.5 Pretrained models and experiments

- Find **pretrained DiffWave versions** (sources / GitHub links).
- Test one on an audio dataset (or a portion of one).
- Show performance for the chosen application (speech enhancement, denoising, source separation, etc.) using **appropriate metrics**.

Suggested scenarios:

- **Denoise** a noisy audio dataset (recordings we made), then apply DiffWave to clean it.
- **Cocktail-party problem:** improve the quality of a signal mixed with a particular sound environment (city, train station, …). Start by creating the audio mixture.

> ⚠️ **Important caution:** a standard DiffWave vocoder is **not** automatically a denoiser or source separator. We must choose a model whose task and inputs match our experiment.

## 2.6 Proposed use case

- Propose a **use case** for DiffWave: generating speech as pronounced by a **hearing-impaired speaker**.
- Describe the **approach** first, then detail the **implementation steps**.

> The teacher notes that **understanding how DiffWave works will be strongly valued**.

---

## 3. Our work plan

We will proceed in **small stages**, checking understanding at each step:

| Step | What we do | Status |
|:----:|------------|:------:|
| 1 | Understand the 2-coefficient channel by hand | ⬜ |
| 2 | Find and plot the noiseless class points | ⬜ |
| 3 | Add noise and understand the clouds | ⬜ |
| 4 | Work through Bayesian probabilities and decisions | ⬜ |
| 5 | Measure TEB and draw the boundary | ⬜ |
| 6 | Compare with Wiener | ⬜ |
| 7 | Propose our own separator | ⬜ |
| 8 | Extend to $M = 3$, RSB curves, t-SNE | ⬜ |
| 9 | Study DiffWave and run an experiment | ⬜ |

### Immediate next step

**Just the first small example:** how $c = [1,\;0.5]$ and two received samples turn a ±1 symbol sequence into points on a 2D plot.

Once that is clear, the rest of Part 1 will make much more sense.
