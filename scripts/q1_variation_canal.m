% Effet de c et du bruit sur la géométrie des classes et le TEB (M=P=2).
dossier_scripts = fileparts (mfilename ("fullpath"));
racine = fileparts (dossier_scripts);
addpath (racine, dossier_scripts);

canaux = [1, 0.2; 1, 2; 1, 1.2; 1, -1];  % Un canal par ligne.
P = 2;
M = columns (canaux);
L = M + P - 1;
N = 1000;
variances_vue = [0.05, 0.25, 0.50, 1.00];
rsb_db = 0:2:12;
N_test = 1000000;
taille_lot = 50000;

rng (17, "twister");
d = 2 * randi ([0, 1], 1, N+L-1) - 1;
z = randn (size (d));
indices = (L:L+N-1) - (0:P-1).';
plus = (d(L:end) == 1);
motifs_ref = zeros (L, 2^L);
for i = 0:2^L-1
  motifs_ref(:, i+1) = 2 * dec2bit (i, L-1) - 1;
endfor
classes = motifs_ref(1, :);
ref_plus = (classes == 1);

% Grilles distinctes : normales orientées sur un tour pour la marge,
% normales avec première composante positive pour les pentes à seuil nul.
pas = pi / 1800;
angles = (0:3599) * pas;
normale = @(a) [cos(a); sin(a)];
angles_teb = (-900:900) * pas;
normale_teb = @(a) [cos(a); -sin(a)];
grille = normale (angles);
grille_teb = normale_teb (angles_teb);
options = optimset ("TolX", 1e-12);

K = rows (canaux);
V = numel (variances_vue);
references = cell (1, K);
nuages = cell (K, V);
ecarts_max = zeros (K, V+1);
normales_vue = zeros (P, 2, V, K);
teb = zeros (3, V+numel (rsb_db), K);
for k = 1:K
  c = canaux(k, :);
  CC = zeros (P, L);
  for r = 1:P
    CC(r, r:r+M-1) = c;
  endfor
  references{k} = CC * motifs_ref;
  x0 = filter (c, 1, d);
  for j = 1:V
    x = x0 + sqrt (variances_vue(j)) * z;
    nuages{k, j} = x(indices);
  endfor

  % Écart signé maximal entre les appuis, même s'il n'y a pas de séparation.
  for j = 1:V+1
    if j == 1
      X = references{k};
      pos = ref_plus;
    else
      X = nuages{k, j-1};
      pos = plus;
    endif
    proj = grille.' * X;
    g = min (proj(:, pos), [], 2) - max (proj(:, !pos), [], 2);
    [g_grille, i] = max (g);
    ecart = @(a) min (normale (a).' * X(:, pos)) - max (normale (a).' * X(:, !pos));
    a = fminbnd (@(t) -ecart (t), angles(i)-pas, angles(i)+pas, options);
    ecarts_max(k, j) = max (g_grille, ecart (a));
  endfor

  % Même grille de RSB pour tous les canaux, donc variances adaptées à c.
  variances = [variances_vue, sum(c.^2) * 10.^(-rsb_db/10)];
  poids_wiener = zeros (P, numel (variances));
  poids_teb = zeros (P, numel (variances));
  proj_ref = (grille_teb.' * references{k}) .* classes;
  for j = 1:numel (variances)
    v = variances(j);
    w = (CC * CC.' + v * eye (P)) \ CC(:, 1);
    poids_wiener(:, j) = w;
    risque = @(w) mean (0.5 * erfc (classes .* (w.' * references{k}) / (sqrt (2*v) * norm (w))));
    [~, i] = min (mean (0.5 * erfc (proj_ref / sqrt (2*v)), 2));
    a = angles_teb(i);
    a_fin = fminbnd (@(t) risque (normale_teb (t)), ...
                    max (-pi/2, a-pas), min (pi/2, a+pas), options);
    candidats = [normale_teb(a), normale_teb(a_fin), w/norm(w)];
    [r_min, i] = min (arrayfun (@(l) risque (candidats(:, l)), 1:3));
    assert (r_min <= risque (w) + 1e-14);
    poids_teb(:, j) = candidats(:, i);
    if j <= V
      normales_vue(:, :, j, k) = [w, poids_teb(:, j)];
    endif
  endfor

  % Les trois décisions utilisent les mêmes fenêtres indépendantes. Réutiliser
  % aussi les motifs et le bruit normalisé aux différents RSB et pour chaque c.
  rng (33, "twister");
  erreurs = zeros (3, numel (variances));
  for debut = 1:taille_lot:N_test
    n = min (taille_lot, N_test-debut+1);
    motifs = 2 * randi ([0, 1], L, n) - 1;
    Z = randn (P, n);
    X0 = CC * motifs;
    real_plus = (motifs(1, :) == 1);
    for j = 1:numel (variances)
      X = X0 + sqrt (variances(j)) * Z;
      post = probabilites_bayesiennes (X, references{k}, ref_plus, variances(j));
      d_map = (post(1, :) >= post(2, :));
      d_wiener = (poids_wiener(:, j).' * X >= 0);
      d_teb = (poids_teb(:, j).' * X >= 0);
      erreurs(:, j) += sum ([d_map; d_wiener; d_teb] != real_plus, 2);
    endfor
  endfor
  teb(:, :, k) = erreurs / N_test;
  fprintf ("Canal [%g; %g] | Écart sans bruit : %+.6f\n", c, ecarts_max(k, 1));
  fprintf ("  Variance | Écart du nuage | TEB MAP / Wiener / droite théorique (%%)\n");
  fprintf ("  %8.2f | %+.6f | %.5f / %.5f / %.5f\n", ...
           [variances_vue; ecarts_max(k, 2:end); 100*teb(:, 1:V, k)]);
  fprintf ("  RSB (dB) | TEB MAP / Wiener / droite théorique (%%)\n");
  fprintf ("  %8.0f | %.5f / %.5f / %.5f\n", [rsb_db; 100*teb(:, V+1:end, k)]);
endfor

dossier_figures = fullfile (racine, "figures");
if !isfolder (dossier_figures)
  mkdir (dossier_figures);
endif
tracer_variation_canal (canaux, nuages, plus, references, ref_plus, variances_vue, ...
                        normales_vue, rsb_db, teb, dossier_figures);
