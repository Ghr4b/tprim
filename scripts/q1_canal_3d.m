function resultat = q1_canal_3d (c = [1, 0.5, 0.2], N = 1000)
  dossier_scripts = fileparts (mfilename ("fullpath"));
  racine = fileparts (dossier_scripts);
  addpath (racine);
  c = c(:).';
  M = numel (c);
  P = 3;
  assert (M == 3 && c(1) != 0 && c(end) != 0 && isreal (c) && all (isfinite (c)), ...
          "Choisir trois coefficients réels finis, avec c(0) et c(2) non nuls.");
  assert (isscalar (N) && N >= 2 && N == fix (N), "N doit être un entier supérieur ou égal à 2.");
  L = M + P - 1;
  variances_vue = [0.05, 0.25, 0.50, 1.00];
  rsb_db = 0:2:12;
  variances = [variances_vue, sum(c.^2) * 10.^(-rsb_db/10)];
  N_test = 1000000;
  taille_lot = 50000;

  CC = zeros (P, L);
  for r = 1:P
    CC(r, r:r+M-1) = c;
  endfor
  motifs_ref = zeros (L, 2^L);
  for i = 0:2^L-1
    motifs_ref(:, i+1) = 2 * dec2bit (i, L-1) - 1;
  endfor
  references = CC * motifs_ref;
  classes = motifs_ref(1, :);
  ref_plus = (classes == 1);

  rng (17, "twister");
  d = 2 * randi ([0, 1], 1, N+L-1) - 1;
  z = randn (size (d));
  indices = (L:L+N-1) - (0:P-1).';
  plus = (d(L:end) == 1);
  assert (any (plus) && any (!plus), "Le nuage doit contenir les deux classes.");
  x0 = filter (c, 1, d);
  V = numel (variances_vue);
  nuages = cell (1, V);
  for j = 1:V
    x = x0 + sqrt (variances_vue(j)) * z;
    nuages{j} = x(indices);
  endfor

  % Deux angles décrivent les normales unitaires ; balayage à 2 degrés.
  [azimut, elevation] = ndgrid ((-180:2:178)*pi/180, (-90:2:90)*pi/180);
  angles = [azimut(:).'; elevation(:).'];
  grille = normale (angles);
  options = optimset ("Display", "off", "TolX", 1e-10, "TolFun", 1e-13);
  ecarts = zeros (1, V+1);
  intersection = false (1, V+1);
  [ecarts(1), intersection(1)] = ecart_3d (references, ref_plus, angles, grille, options);
  for j = 1:V
    [ecarts(j+1), intersection(j+1)] = ecart_3d (nuages{j}, plus, angles, grille, options);
  endfor

  % TEB théorique gaussien, évalué avant de tirer les fenêtres de test.
  poids_wiener = zeros (P, numel (variances));
  poids_teb = zeros (P, numel (variances));
  risques = zeros (2, numel (variances));
  proj_ref = (grille.' * references) .* classes;
  for j = 1:numel (variances)
    v = variances(j);
    w = (CC * CC.' + v * eye (P)) \ CC(:, 1);
    risque = @(u) mean (0.5 * erfc ((classes .* (u.' * references)) / (sqrt(2*v)*norm(u))));
    [~, i] = min (mean (0.5 * erfc (proj_ref / sqrt (2*v)), 2));
    a = angles(:, i);
    a_w = [atan2(w(2), w(1)); atan2(w(3), hypot(w(1), w(2)))];
    a1 = fminsearch (@(t) risque (normale (t)), a, options);
    a2 = fminsearch (@(t) risque (normale (t)), a_w, options);
    candidats = [w/norm(w), normale(a), normale(a1), normale(a2)];
    [r_min, i] = min (arrayfun (@(l) risque (candidats(:, l)), 1:columns (candidats)));
    poids_wiener(:, j) = w;
    poids_teb(:, j) = candidats(:, i);
    risques(:, j) = [risque(w); r_min];
  endfor

  rng (33, "twister");
  erreurs = zeros (3, numel (variances));
  for debut = 1:taille_lot:N_test
    n = min (taille_lot, N_test-debut+1);
    motifs = 2 * randi ([0, 1], L, n) - 1;
    Z = randn (P, n);
    X0 = CC * motifs;
    cible = (motifs(1, :) == 1);
    for j = 1:numel (variances)
      X = X0 + sqrt (variances(j)) * Z;
      post = probabilites_bayesiennes (X, references, ref_plus, variances(j));
      decisions = [post(1, :) >= post(2, :);
                   poids_wiener(:, j).' * X >= 0;
                   poids_teb(:, j).' * X >= 0];
      erreurs(:, j) += sum (decisions != cible, 2);
    endfor
  endfor
  teb = erreurs / N_test;

  fprintf ("M=P=3 | c = [%g; %g; %g] | %d références\n", c, columns (references));
  fprintf ("Écart sans bruit : %+.6f\n", ecarts(1));
  fprintf ("  Variance | Écart du nuage | TEB MAP / Wiener / plan optimisé (%%)\n");
  fprintf ("  %8.2f | %+.6f | %.5f / %.5f / %.5f\n", ...
           [variances_vue; ecarts(2:end); 100*teb(:, 1:V)]);
  fprintf ("  RSB (dB) | TEB MAP / Wiener / plan optimisé (%%)\n");
  fprintf ("  %8.0f | %.5f / %.5f / %.5f\n", [rsb_db; 100*teb(:, V+1:end)]);
  fprintf ("TEB théoriques Wiener / plan optimisé à v = %.2f : %.8f / %.8f %%\n", ...
           variances_vue(1), 100*risques(:, 1));

  dossier_figures = fullfile (racine, "figures");
  if !isfolder (dossier_figures)
    mkdir (dossier_figures);
  endif
  tracer_canal_3d (c, nuages, plus, references, ref_plus, variances_vue, ...
                   poids_wiener(:, 1), poids_teb(:, 1), rsb_db, teb, dossier_figures);
  resultat = struct ("CC", CC, "references", references, "ref_plus", ref_plus, ...
                     "ecarts", ecarts, "intersection", intersection, "erreurs", erreurs, ...
                     "teb", teb, "risques", risques, "variances", variances, ...
                     "poids_wiener", poids_wiener, "poids_teb", poids_teb);
endfunction

function W = normale (t)
  a = t(1, :);
  e = t(2, :);
  W = [cos(e).*cos(a); cos(e).*sin(a); sin(e)];
endfunction

function [g, se_coupent] = ecart_3d (X, plus, angles, grille, options)
  A = X(:, plus);
  B = X(:, !plus);
  % Sur une direction, seuls les sommets des enveloppes peuvent être extrêmes.
  A = sommets (A);
  B = sommets (B);
  [g_grille, i] = max (min (grille.' * A, [], 2) - max (grille.' * B, [], 2));
  ecart = @(t) min (normale(t).' * A) - max (normale(t).' * B);
  t = fminsearch (@(t) -ecart (t), angles(:, i), options);
  g = max (g_grille, ecart (t));
  se_coupent = false;
  if g <= 0
    % Certifier l'absence de séparation stricte, indépendamment de la grille :
    % chercher deux combinaisons convexes de sommets donnant le même point.
    n = columns (A);
    m = columns (B);
    E = [A, -B; ones(1, n), zeros(1, m); zeros(1, n), ones(1, m)];
    b = [0; 0; 0; 1; 1];
    [u, ~, err, info] = glpk (zeros(n+m, 1), E, b, zeros(n+m, 1), [], "SSSSS");
    se_coupent = (err == 0 && any (info.status == [2, 5]) && ...
                   norm (E*u-b, Inf) < 1e-8 && min (u) >= -1e-8);
    assert (se_coupent, "Intersection des enveloppes non confirmée pour cet écart négatif.");
  endif
endfunction

function X = sommets (X)
  if columns (X) > 4 && rank (X - X(:, 1)) == 3
    facettes = convhulln (X.');
    X = X(:, unique (facettes(:)));
  endif
endfunction
