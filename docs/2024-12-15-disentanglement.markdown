---
layout:     post
title:      "Disentangling Disentanglement: Independent Factors in Generative Models"
date:       2024-12-15 21:39:00 +0100
last_modified_at: 2026-12-29
author:     Carl Allen
paper-link: https://openreview.net/pdf?id=3Kq1axaXfK
link-text:  "[paper]"
categories: Theory

---

{% include_relative _includes/head.html %}

<p align="center">
  <img src="/assets/disentanglement/banner.jpg" alt="Illustration introducing disentanglement" style="display: block; width: 100%; height: 100px; object-fit: cover; margin: 0 auto;" />
</p>

<table>
  <tr>
    <th>This post summarises <a href="https://openreview.net/pdf?id=3Kq1axaXfK">Disentanglement as Identifiable Pushforward Factorisation (Allen, NeurIPS 2026)</a>: a geometric account of independent factors in generative models, when those factors are identifiable, and why VAEs often favour related structure.</th>
  </tr>
</table>

<p><small>Updated 29 December 2026 to reflect the final paper.</small></p>

**Disentanglement** is an intriguing phenomenon observed in generative latent variable models, such as [Variational Autoencoders (VAEs)][VAE] and Generative Adversarial Networks (GANs). Changing a *single* latent dimension can change a recognisable feature of an image, such as its orientation or lighting, while other features remain approximately fixed. Related control over image properties also appears in latent diffusion models (Figure 1).

This is useful: beyond generating realistic samples, we would like a model with **independently usable controls over how the data vary**. It is also intriguing because, in models such as VAEs, those controls can emerge without labels or an objective explicitly asking for them. What structure has the model found, and why should its latent dimensions align with it?

<style>
.disentanglement-figure { margin: 1.5em 0; text-align: center; }
.disentanglement-figure img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
.disentanglement-figure figcaption { margin-top: 0.6em; font-size: 0.85em; line-height: 1.5; }
.disentanglement-examples { display: grid; grid-template-columns: 3fr 1fr; align-items: center; gap: 0.75em; }
.disentanglement-examples .traversal-rows img + img { margin-top: 0.3em; }
.post-content .MathJax_Display, .post-content .MJXc-display { max-width: 100%; overflow-x: auto; overflow-y: hidden; box-sizing: border-box; padding: 0.3em 0; }
@media (max-width: 550px) {
  .disentanglement-examples { grid-template-columns: 1fr; }
  .disentanglement-examples .style-example { max-width: 180px; margin: 0.5em auto 0; }
  .post-content .MathJax_Display, .post-content .MJXc-display { text-align: left !important; }
}
</style>

<figure class="disentanglement-figure">
  <div class="disentanglement-examples">
    <div class="traversal-rows">
      <img src="/assets/disentanglement/faces2.png" alt="A row of generated faces showing a controlled change in appearance" />
      <img src="/assets/disentanglement/numbers.png" alt="A row of generated digits showing a controlled change in style" />
      <img src="/assets/disentanglement/frogs.png" alt="A row of generated frogs showing a controlled change in appearance" />
    </div>
    <div class="style-example">
      <img src="/assets/disentanglement/diffusion_church.png" alt="Examples of transferring an image style in a diffusion model" />
    </div>
  </div>
  <figcaption><strong>Figure 1.</strong> Examples motivating disentanglement: controlled variation along latent directions (left), and style editing in a diffusion model (right). Images from <a href="https://arxiv.org/pdf/2002.03754">Voynov &amp; Babenko (2020)</a> and <a href="https://openaccess.thecvf.com/content/CVPR2023/papers/Wu_Uncovering_the_Disentanglement_Capability_in_Text-to-Image_Diffusion_Models_CVPR_2023_paper.pdf">Wu et al. (2023)</a>.</figcaption>
</figure>

$$\bullet$$ **Motivation**: A generative model can fit the data distribution while organising its latent variables in many different ways. Even requiring those variables to be statistically independent does not generally select a unique description.[^nonlinear-ica] To identify factors, we need additional structure: for example, information from time or paired observations, or restrictions on the generating function. We investigate the latter approach.

Images make the phenomenon easy to see, but the question is more general. We might also want to discover independent sources of variation in signals or scientific measurements where we cannot simply look at an example and name what changed. This is part of the appeal of understanding disentanglement at the level of the data distribution.

$$\bullet$$ **Approach**: Earlier work connected VAE disentanglement to *orthogonal columns of the decoder's Jacobian*.[^rolinek][^kumarpoole] We develop a density-level definition, show that it corresponds to **two** conditions on the generator, and establish when its factors are unique. We then return to VAEs to explain why a seemingly innocuous computational choice, diagonal posterior covariance, can favour this geometry.

---

**TL;DR**:

1. **What is separated?** We define independent factors as one-dimensional densities along curves, or *seams*, on the generated data manifold, each controlled by one latent coordinate.
2. **What makes them independent?** Orthogonal Jacobian columns align latent axes with seams (**C1**). A second condition makes each seam's stretching depend only on its own coordinate (**C2**). Together they characterise this particular notion of disentanglement.
3. **Are the factors unique?** Within this class, and when the intrinsic log-density Hessian has distinct eigenvalues, the distribution determines the seam directions up to permutation and sign.
4. **Why do VAEs often find related structure?** An exact covariance identity explains a preference induced by diagonal posteriors. The resulting training mechanism is approximate, which helps explain why the effect is variable.

---

### (A) Independent Factors in the Generated Distribution

We begin with the usual ingredients of a latent variable model: independent latent variables $$z\in\mathcal Z\subseteq\mathbb R^m$$ and a generator $$d:\mathcal Z\to\mathcal X\subseteq\mathbb R^n$$, with $$m\leq n$$:

$$
x=d(z),\qquad p(z)=\prod_{i=1}^{m}p_i(z_i).
$$

For the geometric results, we assume the generator is smooth and injective, with a full-rank Jacobian on the region considered. It is therefore invertible *onto its image*, the manifold $$\mathcal M_d=\{d(z):z\in\mathcal Z\}$$. This need not fill the ambient data space: a low-dimensional surface can sit inside a much larger pixel space.

> A **pushforward distribution** is the distribution of a function's output when its input is random. We write $$p_\mu$$ for its density on $$\mathcal M_d$$, measured relative to the volume induced by the Euclidean metric in data space.

The function could be a VAE decoder, a GAN generator or a flow. For a noisy VAE likelihood, $$d(z)=\mathbb E[x\mid z]$$ describes the *mean* manifold; the density on this manifold is different from the full noisy observation density $$p_\theta(x)$$.

#### The linear case

For intuition, consider $$d(z)=Dz$$ with a standard Gaussian prior. The output is Gaussian on a linear subspace. If its principal variances are distinct, the data distribution has a distinguished set of principal axes. But the isotropic latent prior can be rotated without changing its distribution, so an arbitrary fitted decoder need not align latent axes with those data axes.

Consider an aligned decoder $$D=US$$, where $$U$$ has orthonormal columns and $$S$$ is diagonal with positive entries $$s_i$$. In the data coordinates defined by $$U$$,

$$
u=U^\top x=Sz,\qquad u_i=s_i z_i.
$$

Each $$u_i$$ depends on a different independent $$z_i$$. Thus the $$u_i$$ are independent, and changing one latent coordinate changes one of these components. This gives a simple example of the structure we want.

<figure class="disentanglement-figure">
  <img src="/assets/disentanglement/linear.png" alt="An independent latent prior mapped by a linear decoder onto orthogonal directions in a data subspace" width="600" />
  <figcaption><strong>Figure 2.</strong> A linear decoder $d:\mathcal Z\to\mathcal X$. With an aligned decoder, latent coordinate lines (blue) map to independent component directions in data space (red).</figcaption>
</figure>

For a nonlinear generator, the corresponding directions can turn as we move through the data. We need to understand both their geometry and the probability density along them.

### (B) From Directions to Independent Seams

At a point $$z$$, the generator's Jacobian $$J_z$$ describes how a small change in the latent variables changes the output. Its singular value decomposition,

$$
J_z=U_zS_zV_z^\top,
$$

pairs directions in latent space (columns of $$V_z$$) with directions tangent to the data manifold (columns of $$U_z$$). The singular values $$s_i(z)>0$$ give their local stretching. Following one of these directions from point to point traces a curve on the manifold: a **seam**.[^regularity]

<figure class="disentanglement-figure">
  <img src="/assets/disentanglement/non_linear.png" alt="Latent coordinate lines mapped to curved seams on a generated manifold" width="600" />
  <figcaption><strong>Figure 3.</strong> A nonlinear decoder $d:\mathcal Z\to\mathcal X$. Latent axes map to the illustrated seams when C1 holds. Their directions and stretching can vary across the manifold; C2 imposes an additional restriction on that stretching.</figcaption>
</figure>

How does probability change under this map? Stretching a region spreads its probability over a larger volume, reducing the density. The manifold change-of-variables formula gives

$$
\begin{equation}
p_\mu(d(z))
=\frac{p(z)}{\sqrt{\det(J_z^\top J_z)}}
=\prod_{i=1}^{m}\frac{p_i(z_i)}{s_i(z)}.
\tag{1}\label{eq:density}
\end{equation}
$$

We have a product, but **a product alone does not imply independent factors**: each denominator $$s_i(z)$$ may depend on every latent coordinate. The paper identifies two conditions that give it the required interpretation:

* **C1: align latent axes with seams.** The columns of $$J_z$$ are orthogonal, so $$J_z^\top J_z$$ is diagonal. On the regular region, its right singular vectors coincide with latent coordinate axes, up to relabelling and sign. Varying one $$z_i$$ follows one seam.
* **C2: remove cross-dependence of stretching.** The stretch along that seam depends only on its own coordinate:

$$
\frac{\partial s_i}{\partial z_j}=0\quad\text{for }i\ne j,
\qquad\text{so }s_i(z)=s_i(z_i).
$$

A simple example shows why C2 matters. On a sector with $$0<r<1$$ and $$0<\theta<\pi$$, the polar map $$d(r,\theta)=(r\cos\theta,r\sin\theta)$$ has orthogonal radial and angular directions. But their stretches are $$1$$ and $$r$$: moving through the same angle covers more distance at a larger radius. Even if radius and angle are statistically independent, their geometric stretching is coupled. C1 holds, while C2 fails.

When both conditions hold, distance along the $$i$$th seam can be measured by an arc-length coordinate

$$
u_i(z_i)=\int_{z_{i,0}}^{z_i}s_i(t)\,dt.
$$

Each $$u_i$$ is a function of only one independent latent variable. Its one-dimensional density is $$f_i(u_i(z_i))=p_i(z_i)/s_i(z_i)$$, so Equation \eqref{eq:density} becomes

$$
\begin{equation}
p_\mu(d(z))=\prod_{i=1}^{m}f_i(u_i(z_i)).
\tag{2}\label{eq:factorisation}
\end{equation}
$$

> **Independent-factor disentanglement**: the manifold density factorises into independent one-dimensional seam densities, each obtained by varying a distinct latent coordinate. Under the paper's assumptions, **this definition holds if and only if C1 and C2 hold**.

C2 is automatic for a linear generator because its Jacobian, and therefore its singular values, are constant. It is the additional restriction needed to extend this particular linear intuition to nonlinear generators.

### (C) When Are the Factors Identifiable?

A model can have independent factors without those factors being uniquely determined by the observed distribution. Could a second generator, fitting exactly the same data, produce a different set of seams?

Within the C1–C2 class, the density provides a way to answer this. In the orthonormal arc-length coordinates above,

$$
\log p_\mu(x)=\sum_i\log f_i(u_i).
$$

The intrinsic Hessian of the log density is therefore diagonal in these coordinates: its eigenvectors follow the seams, with eigenvalues $$\frac{d^2}{du_i^2}\log f_i(u_i)$$. If those eigenvalues are distinct, they select the seam directions uniquely, apart from their order and orientation.

Consequently, **two generators satisfying C1–C2 and producing the same manifold density must recover the same seam directions**, under the regularity and distinct-eigenvalue assumptions. With standard Gaussian priors, the paper obtains identification up to permutation and sign. Allowing different factorised priors also allows each latent coordinate to be reparameterised separately.

This is a positive identifiability result for a restricted class of nonlinear generators. Classical nonlinear ICA is unidentifiable when the mixing function is unrestricted; positive results become possible by specifying additional structure.[^nonlinear-ica][^function-classes] Here that structure has a direct interpretation in terms of the generated density and the generator's derivatives. It does not depend on the mechanism used to train a VAE.

There is still a distinction between identifying these statistical factors and naming them “lighting”, “shape” or some other human concept. Recovering particular factors of interest requires a reason the true generating process satisfies the class assumptions. We return to that question below.

### (D) Why VAEs Often Favour This Geometry

We now return to the original puzzle: why might a VAE discover related structure without being explicitly asked to?

A Gaussian VAE uses a standard Gaussian prior and models

$$
q_\phi(z\mid x)=\mathcal N(z;e(x),\Sigma_x),
\qquad
p_\theta(x\mid z)=\mathcal N(x;d(z),\sigma^2I).
$$

The approximate posterior covariance $$\Sigma_x$$ is usually diagonal, largely for computational efficiency. But this restriction also affects the decoder learned during training.

At $$\beta=1$$, the ELBO for an observation is its model log likelihood minus the KL divergence between the approximate and true posteriors. Thus two decoders can fit the data equally well while one has a posterior that the variational family can represent more accurately. A diagonal family gives the model a preference for decoders compatible with it.

The paper makes the connection to decoder geometry precise through an exact identity. For a fixed decoder, an *unrestricted* optimal Gaussian covariance satisfies

$$
\begin{equation}
\begin{aligned}
(\Sigma_x^*)^{-1}
&=I-\frac{1}{\beta}\mathbb E_q\!\left[\nabla_z^2\log p_\theta(x\mid z)\right]\\[4pt]
&=I+\frac{1}{\beta\sigma^2}\mathbb E_q\!\left[
J_z^\top J_z-\sum_k(x_k-d_k(z))\,\nabla_z^2d_k(z)
\right].
\end{aligned}
\tag{3}\label{eq:covariance}
\end{equation}
$$

Here $$q(z\mid x)$$ is the Gaussian at that unrestricted optimum. The first term involves Jacobian orthogonality; the second involves the decoder's second derivatives, weighted by reconstruction residuals. This extends earlier approximate relationships.[^rolinek][^kumarpoole]

A diagonal covariance can attain this unrestricted optimum only if the right-hand side is diagonal. Under joint training, this favours decoders with compatible derivative structure. However, the identity constrains an **expectation of a difference**: it does not force each term to be diagonal at every point. The paper connects separate diagonality near posterior-supported regions to C1 and, with accurate reconstruction and concentrated posteriors, to C2 at first order.

> **Take-away**: the covariance identity is exact, while its implication for trained VAEs is a conditional, approximate mechanism. Diagonal posteriors can favour the geometry required for independent seam factors; they do not guarantee that training produces it everywhere.

This also gives plausible reasons for the variability of disentanglement reported in practice.[^locatello]

#### What the experiments show

The linear case makes the distinction particularly clear. Both full- and diagonal-posterior VAEs can fit the same Gaussian data. With diagonal posteriors, the learned decoder aligns latent axes with the data's independent principal components; a full-posterior model can retain an arbitrary latent rotation.

<figure class="disentanglement-figure">
  <a href="/assets/disentanglement/final_linear_results.png"><img src="/assets/disentanglement/final_linear_results.png" alt="Linear VAE experiment comparing distribution fit, latent-axis alignment and learned component directions for diagonal and full posteriors" /></a>
  <figcaption><strong>Figure 4.</strong> Linear experiment from the final paper (Figure 2). Both models fit the distribution (left), but diagonal posteriors induce axis alignment (centre) and align traversals with the independent components (right). Click to enlarge.</figcaption>
</figure>

On dSprites, stronger derivative diagonality broadly accompanies better recovery of known generative factors for diagonal-posterior models as $$\beta$$ increases. Full-posterior models do not show the same clear trend. The evidence for Jacobian orthogonality is stronger than that for the Hessian structure. CelebA experiments provide further qualitative support through face traversals and the geometry of active latent dimensions.

<figure class="disentanglement-figure">
  <a href="/assets/disentanglement/final_nonlinear_results.png"><img src="/assets/disentanglement/final_nonlinear_results.png" alt="dSprites results comparing factor-recovery scores, latent-factor information and decoder derivative structure for diagonal and full posterior VAEs" /></a>
  <figcaption><strong>Figure 5.</strong> Nonlinear experiments from the final paper (Figure 4), averaged over multiple runs. For diagonal posteriors, stronger Jacobian diagonality broadly accompanies improved factor recovery as $\beta$ increases; full posteriors do not show the same clear trend. Click to enlarge.</figcaption>
</figure>

#### What does $\beta$ change?

For the Gaussian likelihood with fixed $$\sigma^2$$, multiplying the KL term by $$\beta$$ is equivalent, up to a positive scaling of the objective and an additive constant, to using observation variance $$\beta\sigma^2$$ in an ordinary ELBO.

The paper's analysis suggests that wider posteriors and greater overlap broaden where compatible decoder geometry is encouraged. This helps explain the familiar tendency for larger $$\beta$$ to improve disentanglement while making reconstructions blurrier. It also motivates an experiment: start with a larger $$\beta$$ to encourage alignment, then reduce it to sharpen reconstruction. The paper's dSprites experiment with $$\beta:1\to10^{-3}$$ illustrates this possibility.

The generator geometry is relevant beyond VAEs. Jacobian orthogonality penalties in GANs target C1 directly, while penalties on mixed generator derivatives relate to the second-order structure above. The general factorisation and identifiability results apply to the generator; the diagonal-posterior argument is one way a particular model family can be biased towards that structure.

---

### Final Remarks

We have connected a familiar visual phenomenon to a precise special case: independent densities along manifold seams, derivative conditions that characterise them, and assumptions under which the density selects those seams uniquely. This gives a concrete example of what **generative modelling with identifiable controls** can mean.

The result also makes the next question precise: **which natural features fit this class, and how can the class be broadened?** In the arc-length coordinates $$u_i$$, C1–C2 make the induced metric the identity, so the regular region is *intrinsically flat*, even though it can bend in the surrounding data space. A sphere patch is outside this class. Meaningful factors can also interact: rotating a larger object can change the image more than rotating a smaller one, much like the radius-and-angle example. We should therefore distinguish three questions:

* **Can the factors be recovered?** The generator must preserve their information; injectivity is an assumption here.
* **Are they uniquely determined?** The paper provides a positive answer within its restricted class and spectral assumptions.
* **Does that class describe the variation we care about?** The empirical examples give partial encouragement, but this remains a separate scientific question.

These distinctions suggest several interesting directions:

* Which natural variations satisfy C1, C2, or related conditions, and why? Which choice of data-space geometry makes those conditions meaningful?
* Can we broaden the identifiable class to allow interactions between factors, intrinsic curvature or groups of coordinates?
* Can generator constraints be enforced more directly, retaining the useful effect across architectures and training runs?
* Can such models discover independent factors in data where we do not already know what to look for?

If any of these questions are of interest and you would like to collaborate, please feel free to get in touch by [email](mailto:carl_a@me.com) or [Bluesky](https://bsky.app/profile/carl-allen.bsky.social).

Thanks for reading! We welcome constructive feedback and discussion.

[paper]: https://openreview.net/pdf?id=3Kq1axaXfK
[VAE]: https://arxiv.org/pdf/1312.6114

[^rolinek]: [Variational Autoencoders Pursue PCA Directions (by Accident); Rolinek et al. (2019)](https://arxiv.org/pdf/1812.06775).
[^kumarpoole]: [On Implicit Regularization in β-VAEs; Kumar & Poole (2020)](https://arxiv.org/pdf/2002.00041).
[^nonlinear-ica]: [Nonlinear Independent Component Analysis: Existence and Uniqueness Results; Hyvärinen & Pajunen (1999)](https://www.cs.helsinki.fi/u/ahyvarin/papers/NN99.pdf). The non-identifiability result concerns unrestricted nonlinear mixing; it does not exclude positive results for restricted classes.
[^function-classes]: For earlier restricted-class results, see, for example, [Function Classes for Identifiable Nonlinear Independent Component Analysis; Buchholz et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6c5da478b9d13f541993d67897a0bb30-Abstract-Conference.html). Section 8 of the [final paper][paper] discusses the relation to this and other approaches.
[^regularity]: The paper works on a connected regular region where the Jacobian has full column rank and distinct positive singular values, allowing its singular directions to be followed consistently. This condition on the Jacobian is separate from the distinct-eigenvalue assumption for the intrinsic log-density Hessian used in the identifiability result. See Sections 2–4 and 6 of the [paper][paper].
[^locatello]: [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations; Locatello et al. (2019)](https://arxiv.org/pdf/1811.12359).
