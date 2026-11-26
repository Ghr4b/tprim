% Comparaison Wiener / MAP : cas de la figure 2 et deux cas à bruit fort.
dossier_scripts = fileparts (mfilename ("fullpath"));
racine = fileparts (dossier_scripts);
addpath (racine, dossier_scripts);

% Reproduire l'échantillon de q1_observations_bruitees.m sans réécrire ses figures.
c = [1, 0.5];
P = 2;
N = 1000;
variances = [0.01, 0.05, 0.25, 0.50, 0.75, 1.00];
M = numel (c);
L = M + P - 1;
rng (17, "twister");
d = 2 * randi ([0, 1], 1, N+L-1) - 1;
x_sans_bruit = filter (c, 1, d);
z = randn (size (d));
indices = (L:L+N-1) - (0:P-1).';
etiquettes = d(L:end);
plus = (etiquettes == 1);

CC = zeros (P, L);
for r = 1:P
  CC(r, r:r+M-1) = c;
endfor
motifs = zeros (L, 2^L);
for i = 0:2^L-1
  motifs(:, i+1) = 2 * dec2bit (i, L-1) - 1;
endfor
references = CC * motifs;
ref_plus = (motifs(1, :) == 1);

K = numel (variances);
nuages = cell (1, K);
poids_wiener = zeros (P, K);
decisions_wiener = cell (1, K);
decisions_map = cell (1, K);
erreurs_wiener = zeros (1, K);
erreurs_map = zeros (1, K);
R_sans_bruit = CC * CC.';  % Les symboles iid de signe ±1 ont pour covariance I.
p_xd = CC(:, 1);          % Corrélation de x(n) vectoriel avec le symbole courant d(n).

for k = 1:K
  x = x_sans_bruit + sqrt (variances(k)) * z;
  X = x(indices);
  nuages{k} = X;

  R_x = R_sans_bruit + variances(k) * eye (P);
  w = R_x \ p_xd;
  poids_wiener(:, k) = w;
  scores = w.' * X;
  decisions_wiener{k} = 2 * (scores >= 0) - 1;
  erreurs_wiener(k) = nnz (decisions_wiener{k} ~= etiquettes);

  P_post = probabilites_bayesiennes (X, references, ref_plus, variances(k));
  decisions_map{k} = 2 * (P_post(1, :) >= P_post(2, :)) - 1;
  erreurs_map(k) = nnz (decisions_map{k} ~= etiquettes);
endfor
teb_wiener = erreurs_wiener / N;
teb_map = erreurs_map / N;

fprintf ("Variance | w(1)      w(2)      | Wiener (erreurs / TEB) | MAP (erreurs / TEB)\n");
for k = 1:K
  fprintf ("%8.2f | %9.6f %9.6f | %4d/%d  %5.2f %%  | %4d/%d  %5.2f %%\n", ...
           variances(k), poids_wiener(1, k), poids_wiener(2, k), ...
           erreurs_wiener(k), N, 100*teb_wiener(k), erreurs_map(k), N, 100*teb_map(k));
endfor

dossier_figures = fullfile (racine, "figures");
if !isfolder (dossier_figures)
  mkdir (dossier_figures);
endif

tracer_comparaison_wiener (nuages, plus, references, ref_plus, variances, ...
                           poids_wiener, teb_map, teb_wiener, ...
                           fullfile (dossier_figures, "q1_comparaison_wiener_map_6_variances.png"));
