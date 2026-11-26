% Comparaison des droites géométrique, de Wiener et à TEB théorique minimal.
dossier_scripts = fileparts (mfilename ("fullpath"));
racine = fileparts (dossier_scripts);
addpath (racine, dossier_scripts);

c = [1, 0.5];
P = 2;  % La recherche angulaire ci-dessous est en deux dimensions.
N = 1000;
variance = 0.05;
M = numel (c);
L = M + P - 1;
CC = zeros (P, L);
for r = 1:P
  CC(r, r:r+M-1) = c;
endfor

% Reconstituer le nuage de la figure 2 sans relancer les calculs précédents.
rng (17, "twister");
d = 2 * randi ([0, 1], 1, N+L-1) - 1;
z = randn (size (d));
x = filter (c, 1, d) + sqrt (variance) * z;
indices = (L:L+N-1) - (0:P-1).';
X = x(indices);
etiquettes = d(L:end);
plus = (etiquettes == 1);
assert (any (plus) && any (!plus), "Le nuage doit contenir les deux classes.");

% Écarter au maximum deux droites d'appui parallèles, puis prendre leur milieu.
X_plus = X(:, plus);
X_moins = X(:, !plus);
projeter = @(theta, points) [cos(theta), sin(theta)] * points;
ecart = @(theta) min (projeter (theta, X_plus)) - max (projeter (theta, X_moins));
pas = pi / 1800;  % 0,1 degré
angles = (0:3599) * pas;
[~, k] = max (arrayfun (ecart, angles));
theta = fminbnd (@(a) -ecart (a), angles(k)-pas, angles(k)+pas, ...
                optimset ("TolX", 1e-12));
if ecart (angles(k)) > ecart (theta)
  theta = angles(k);
endif
w_marge = [cos(theta); sin(theta)];
a_plus = min (w_marge.' * X_plus);
a_moins = max (w_marge.' * X_moins);
assert (a_plus > a_moins, "Aucun écart positif sur le nuage étudié.");
seuil = (a_plus + a_moins) / 2;

% Mettre les deux normales à la norme 1 pour mesurer de vraies distances.
w_wiener = (CC * CC.' + variance * eye (P)) \ CC(:, 1);
w_wiener /= norm (w_wiener);
scores_marge = w_marge.' * X - seuil;
scores_wiener = w_wiener.' * X;
gamma_marge = min (etiquettes .* scores_marge);
gamma_wiener = min (etiquettes .* scores_wiener);
err_marge = (scores_marge >= 0) != plus;
err_wiener = (scores_wiener >= 0) != plus;
erreurs_nuage = [nnz(err_marge), nnz(err_wiener)];
assert (abs (gamma_marge - (a_plus-a_moins)/2) < 1e-12);

% TEB sous le modèle gaussien : une probabilité de franchissement par motif.
motifs_ref = zeros (L, 2^L);
for i = 0:2^L-1
  motifs_ref(:, i+1) = 2 * dec2bit (i, L-1) - 1;
endfor
references = CC * motifs_ref;
classes = motifs_ref(1, :);
teb_theorique = @(w, tau) mean (0.5 * erfc ( ...
  classes .* (w.' * references - tau) / (sqrt (2 * variance) * norm (w))));

% theta = atan(alpha) couvre toutes les pentes, sans bornes arbitraires sur alpha.
normale = @(a) [cos(a); -sin(a)];
risque = @(a) teb_theorique (normale (a), 0);
angles_teb = linspace (-pi/2, pi/2, 1801);
[~, k] = min (arrayfun (risque, angles_teb));
assert (k > 1 && k < numel (angles_teb));
theta_affine = fminbnd (risque, angles_teb(k-1), angles_teb(k+1), ...
                        optimset ("TolX", 1e-12));
theta_wiener = atan2 (-w_wiener(2), w_wiener(1));
candidats = [angles_teb(k), theta_affine, theta_wiener];
[~, k] = min (arrayfun (risque, candidats));
theta_teb = candidats(k);
w_teb = normale (theta_teb);
alpha_teb = tan (theta_teb);
alpha_wiener = tan (theta_wiener);

normales = [w_marge, w_wiener, w_teb];
seuils = [seuil; 0; 0];
teb_attendu = arrayfun (@(i) teb_theorique (normales(:, i), seuils(i)), 1:3);
scores_teb = w_teb.' * X;
erreurs_nuage(3) = nnz ((scores_teb >= 0) != plus);
gamma_teb = min (etiquettes .* scores_teb);
assert (teb_attendu(3) <= teb_attendu(2) + 1e-14);

% Vérification du TEB : mêmes essais indépendants pour les trois droites figées.
N_test = 1000000;
taille_lot = 50000;
rng (33, "twister");
erreurs_test = zeros (1, 3);
for debut = 1:taille_lot:N_test
  K = min (taille_lot, N_test-debut+1);
  motifs = 2 * randi ([0, 1], L, K) - 1;
  X_test = CC * motifs + sqrt (variance) * randn (P, K);
  plus_test = (motifs(1, :) == 1);
  decisions = (normales.' * X_test >= seuils);
  erreurs_test += sum (decisions != plus_test, 2).';
endfor

fprintf ("Variance = %.2f | angle = %.6f degrés\n", variance, mod (theta, 2*pi)*180/pi);
fprintf ("Marge : w = [%.8f; %.8f], seuil = %.8f\n", w_marge, seuil);
fprintf ("Appuis : a_+ = %.8f, a_- = %.8f, écart = %.8f\n", a_plus, a_moins, a_plus-a_moins);
fprintf ("Wiener (norme 1) : w = [%.8f; %.8f]\n", w_wiener);
fprintf ("Marge / Wiener : distances = %.8f / %.8f (gain = %.2f %%)\n", ...
         gamma_marge, gamma_wiener, 100*(gamma_marge/gamma_wiener-1));
fprintf ("Pentes : Wiener = %.8f | TEB minimal = %.8f\n", alpha_wiener, alpha_teb);
fprintf ("Droite à TEB minimal : w = [%.8f; %.8f], marge sur le nuage = %.8f\n", w_teb, gamma_teb);
fprintf ("Marge / Wiener / TEB minimal : erreurs sur le nuage = %d / %d / %d\n", erreurs_nuage);
fprintf ("Marge / Wiener / TEB minimal : TEB théorique = %.8f %% / %.8f %% / %.8f %%\n", 100*teb_attendu);
fprintf ("Marge / Wiener / TEB minimal : erreurs sur %d essais = %d / %d / %d\n", N_test, erreurs_test);
fprintf ("Marge / Wiener / TEB minimal : TEB de test = %.5f %% / %.5f %% / %.5f %%\n", 100*erreurs_test/N_test);

dossier_figures = fullfile (racine, "figures");
if !isfolder (dossier_figures)
  mkdir (dossier_figures);
endif
tracer_separateur_marge (X, plus, w_marge, a_plus, a_moins, w_wiener, ...
                        fullfile (dossier_figures, "q1_comparaison_separateur_marge.png"));
tracer_teb_theorique (risque, alpha_wiener, alpha_teb, ...
                      fullfile (dossier_figures, "q1_optimisation_teb_theorique.png"));
tracer_comparaison_trois_droites (X, plus, normales, seuils, ...
                                 fullfile (dossier_figures, "q1_comparaison_trois_droites.png"));
