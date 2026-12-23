import type { ModelKind } from '../../gen/models';

export interface ModelAbout {
  label: string;
  idea: string;
  loss: string;
  /** What a falling training loss tells you, and what it does not. */
  means: string;
  warns: string;
  simplifications: string[];
  math: { tex: string; note: string }[];
}

export const MODELS: Record<ModelKind, ModelAbout> = {
  ae: {
    label: 'Autoencoder',
    idea: 'Squeezes each point through a short code and rebuilds it. It learns a compressed description, not a distribution.',
    loss: 'Squared reconstruction error',
    means: 'Lower means points can be rebuilt more accurately from their codes.',
    warns: 'It says nothing about new samples. The samples here come from a Gaussian fitted to the codes afterwards, so they can land between clusters, where no code was ever trained.',
    simplifications: ['Two hidden layers in each half, with no sparsity, noise or contraction penalty.', 'Sampling from a Gaussian fitted to the codes is an add-on, used here to show why it fails.'],
    math: [{ tex: '\\mathcal L = \\mathbb E\\,\\lVert x - g(f(x)) \\rVert^2', note: 'f encodes, g decodes. With as many code dimensions as data dimensions, copying the input solves this perfectly.' }],
  },
  vae: {
    label: 'Variational autoencoder',
    idea: 'Encodes each point as a small Gaussian cloud and keeps all clouds close to one standard normal, so codes drawn from that normal decode to plausible points.',
    loss: 'Negative evidence lower bound, in nats per point',
    means: 'With β = 1 it is an upper limit on the true negative log-likelihood, so lower is better in a meaningful unit.',
    warns: 'The limit can be loose, and values are only comparable at the same decoder noise. With β other than 1 the training objective is no longer that limit.',
    simplifications: ['The decoder noise is one fixed number instead of being learned.', 'One latent sample per point and step.', 'A diagonal Gaussian posterior, so clouds cannot tilt.'],
    math: [
      { tex: '\\begin{aligned}\\mathcal L = {}& \\mathbb E_{q(z|x)}\\left[-\\log p(x|z)\\right] \\\\ &{}+ \\beta\\,\\mathrm{KL}\\big(q(z|x)\\,\\Vert\\,\\mathcal N(0,I)\\big)\\end{aligned}', note: 'The first term asks for accurate reconstruction, the second for clouds that look like the prior.' },
      { tex: '\\mathrm{KL} = \\tfrac12\\sum_j \\left(\\mu_j^2 + \\sigma_j^2 - 1 - \\log\\sigma_j^2\\right)', note: 'Closed form for a diagonal Gaussian. A latent dimension with KL near zero carries no information.' },
    ],
  },
  gan: {
    label: 'Adversarial network',
    idea: 'A generator turns noise into points while a discriminator learns to tell them from real ones. Each improves against the other.',
    loss: 'Two competing cross-entropies',
    means: 'The two values show the balance of the game. At a perfect tie the discriminator sits at 2 ln 2 = 1.386 and the generator at ln 2 = 0.693.',
    warns: 'Neither value measures sample quality. Losses can sit at the tie while whole regions of the data are missing, so watch coverage instead.',
    simplifications: ['Small fully connected networks with one discriminator step per generator step.', 'The R1 penalty is computed exactly by forward differentiation, which is cheap only because the data has two dimensions.', 'Samples use an average of recent generator weights.'],
    math: [
      { tex: '\\begin{aligned}\\mathcal L_D = {}& -\\mathbb E\\log D(x) - \\mathbb E\\log\\big(1-D(G(z))\\big) \\\\ &{}+ \\tfrac{\\gamma}{2}\\,\\mathbb E\\lVert\\nabla_x D(x)\\rVert^2\\end{aligned}', note: 'The last term is the R1 penalty. It flattens the discriminator around real data and keeps training stable.' },
      { tex: '\\mathcal L_G = -\\mathbb E\\log D(G(z))', note: 'The non-saturating form: it still gives a gradient when the discriminator is winning.' },
    ],
  },
  diffusion: {
    label: 'Diffusion',
    idea: 'Adds noise to data in small steps until nothing is left, learns to predict that noise, and generates by removing it step by step.',
    loss: 'Mean squared error of the predicted noise',
    means: 'Lower means the network separates noise from data better, averaged over all noise levels.',
    warns: 'It never reaches zero, because at high noise the data cannot be recovered. Its size depends on the noise schedule, so compare it only between runs with the same schedule.',
    simplifications: ['The unweighted noise-prediction loss of DDPM, with the fixed posterior variance.', 'A small fully connected network with time given as smooth features, not a U-Net.', 'Far fewer noise levels than the original 1000.', 'Predicted clean points are clipped to the plotted region.'],
    math: [
      { tex: '\\begin{aligned}x_t &= \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon \\\\ \\mathcal L &= \\mathbb E\\,\\lVert \\varepsilon - \\varepsilon_\\theta(x_t,t)\\rVert^2\\end{aligned}', note: 'Any noise level can be reached in one jump, so training never simulates the whole chain.' },
      { tex: '\\nabla_x \\log p_t(x) \\approx -\\varepsilon_\\theta(x,t)\\,/\\,\\sqrt{1-\\bar\\alpha_t}', note: 'The arrows in the plot: the score points towards higher density at this noise level.' },
    ],
  },
  flow: {
    label: 'Flow matching',
    idea: 'Learns a velocity field that carries a cloud of noise to the data. Generating means following the arrows from time 0 to 1.',
    loss: 'Mean squared error of the predicted velocity',
    means: 'Lower means the field is closer to the average direction from noise to data at each place and time.',
    warns: 'It never reaches zero, because paths to different data points cross and the network can only learn their average. Read quality from the distance to held-out data.',
    simplifications: ['Straight paths from independently drawn noise, without minibatch optimal-transport pairing.', 'Fixed-step Euler or Heun integration instead of an adaptive solver.', 'No likelihood is computed, although the method allows it.'],
    math: [
      { tex: '\\begin{aligned}x_t &= (1-t)\\,x_0+t\\,x_1 \\\\ \\mathcal L &= \\mathbb E\\,\\lVert v_\\theta(x_t,t)-(x_1-x_0)\\rVert^2\\end{aligned}', note: 'x₀ is noise and x₁ is data. The minimizer is the average velocity of all paths through a point.' },
      { tex: '\\frac{dx}{dt}=v_\\theta(x,t),\\qquad x(0)\\sim\\mathcal N(0,I)', note: 'Sampling solves this equation. More steps follow the field more closely and cost more network passes.' },
    ],
  },
  nvp: {
    label: 'Normalizing flow',
    idea: 'Bends the plane with a chain of invertible layers until the data looks Gaussian. Running it backwards generates, and the stretching gives an exact density.',
    loss: 'Exact negative log-likelihood, in nats per point',
    means: 'It is the quantity of interest itself. Lower on held-out points means a better density model.',
    warns: 'High likelihood does not guarantee good-looking samples. An invertible map cannot tear the plane, so thin bridges of density remain between separate clusters.',
    simplifications: ['Affine coupling layers as in RealNVP, without batch normalization or multi-scale structure.', 'With two dimensions each layer simply alternates which coordinate it moves.', 'Log-scales are limited to ±2 per layer.'],
    math: [
      { tex: "y_1 = x_1,\\qquad y_2 = x_2\\,e^{s(x_1)} + t(x_1)", note: 'One coupling layer. It is undone exactly without inverting the networks s and t.' },
      { tex: '\\log p(x)=\\log\\mathcal N\\big(f(x);0,I\\big)+\\sum_k s_k', note: 'The change-of-variables formula. The log-determinant is just the sum of the log-scales.' },
    ],
  },
};
export const MODEL_ORDER: ModelKind[] = ['flow', 'diffusion', 'nvp', 'vae', 'gan', 'ae'];

/** Sizes chosen so that every model has roughly nine thousand parameters. */
export const PRESET: Record<ModelKind, { width: number; depth: number; latent: 1 | 2 }> = {
  ae: { width: 64, depth: 2, latent: 1 }, vae: { width: 64, depth: 2, latent: 2 }, gan: { width: 64, depth: 2, latent: 2 },
  diffusion: { width: 64, depth: 3, latent: 2 }, flow: { width: 64, depth: 3, latent: 2 }, nvp: { width: 32, depth: 2, latent: 2 },
};
