% Question 1 : observations bruitées, probabilités et décisions MAP.
dossier_scripts = fileparts (mfilename ("fullpath"));
racine = fileparts (dossier_scripts);
addpath (racine, dossier_scripts);  % dec2bit.m et probabilites_bayesiennes.m

c = [1, 0.5];
P = 2;
N = 1000;
variances = [0.01, 0.05, 0.25, 0.50];

c = c(:).';
M = numel (c);
L = M + P - 1;
rng (17, "twister");

% L-1 symboles supplémentaires pour obtenir N fenêtres sans remplissage par zéro.
d = 2 * randi ([0, 1], 1, N+L-1) - 1;
x_sans_bruit = filter (c, 1, d);
z = randn (size (d));
indices = (L:L+N-1) - (0:P-1).';
etiquettes = d(L:end);
plus = (etiquettes == 1);
moins = ~plus;

nuages = cell (size (variances));
for k = 1:numel (variances)
  % Même séquence et même bruit normalisé : seule l'amplitude du bruit varie.
  x = x_sans_bruit + sqrt (variances(k)) * z;
  nuages{k} = x(indices);
end

for k = 1:numel (variances)
  X = nuages{k};
  % Test de séparabilité stricte : maximiser la plus petite marge signée t.
  if any (plus) && any (moins)
    A = [[X.', ones(N, 1)] .* etiquettes.', -ones(N, 1)];
    [~, t, err, info] = glpk ([zeros(P+1, 1); 1], A, zeros (N, 1), ...
                            [-ones(P, 1); -Inf; -Inf], [ones(P, 1); Inf; Inf], ...
                            repmat ("L", 1, N), repmat ("C", 1, P+2), -1, ...
                            struct ("msglev", 0));
    assert (err == 0 && info.status == 5, "Échec du test de séparabilité.");
    if abs (t) < 1e-8
      t = 0;
    endif
    fprintf ("Variance = %.2f | marge signée maximale = %.6f\n", variances(k), t);
  endif
endfor

CC = zeros (P, L);
for r = 1:P
  CC(r, r:r+M-1) = c;
endfor

% Points de référence : une colonne par motif de L symboles.
motifs = zeros (L, 2^L);
for i = 0:2^L-1
  motifs(:, i+1) = 2 * dec2bit (i, L-1) - 1;
endfor
references = CC * motifs;
ref_plus = (motifs(1, :) == 1);

% Une matrice 2 x N de probabilités pour chaque variance simulée.
probabilites = cell (size (variances));
for k = 1:numel (variances)
  probabilites{k} = probabilites_bayesiennes (nuages{k}, references, ref_plus, variances(k));
end

% Une décision MAP par observation, puis un TEB par variance.
decisions_map = cell (size (variances));
nb_erreurs_map = zeros (size (variances));
teb_map = zeros (size (variances));
for k = 1:numel (variances)
  P_post = probabilites{k};
  decisions_map{k} = 2 * (P_post(1, :) >= P_post(2, :)) - 1;
  nb_erreurs_map(k) = nnz (decisions_map{k} ~= etiquettes);
  teb_map(k) = nb_erreurs_map(k) / numel (etiquettes);
  fprintf ("Variance = %.2f | MAP : %d/%d erreurs | TEB = %.2f %%\n", ...
           variances(k), nb_erreurs_map(k), numel (etiquettes), 100*teb_map(k));
end

% Le calcul est indépendant de P ; la figure de cette question est en 2D.
if P == 2
  tous_les_points = cell2mat (nuages);
  limite = max (1, ceil (max (abs ([references(:); tous_les_points(:)]))));
  nb_colonnes = min (2, numel (variances));
  nb_lignes = ceil (numel (variances) / nb_colonnes);
  fig = figure ("visible", "off", "color", "white", ...
                "position", [0, 0, 1060, 480*nb_lignes+55]);
  couleurs_refs = [0.12, 0.30, 0.52; 0.68, 0.19, 0.15];
  couleurs_bruit = [0.36, 0.65, 0.82; 0.89, 0.57, 0.42];

  for k = 1:numel (variances)
    X = nuages{k};
    ax = subplot (nb_lignes, nb_colonnes, k);
    hold (ax, "on");
    p1 = plot (ax, X(1, plus), X(2, plus), ".", "color", couleurs_bruit(1, :), "markersize", 6);
    p2 = plot (ax, X(1, moins), X(2, moins), ".", "color", couleurs_bruit(2, :), "markersize", 6);
    p3 = plot (ax, references(1, ref_plus), references(2, ref_plus), "+", ...
               "color", couleurs_refs(1, :), "markersize", 10, "linewidth", 2);
    p4 = plot (ax, references(1, !ref_plus), references(2, !ref_plus), "o", ...
               "color", couleurs_refs(2, :), "markersize", 7, "linewidth", 1.7);

    axis (ax, "equal");
    axis (ax, [-limite, limite, -limite, limite]);
    grid (ax, "on");
    box (ax, "on");
    set (ax, "fontsize", 11, "xtick", -limite:limite, "ytick", -limite:limite);
    xlabel (ax, "x(n)");
    ylabel (ax, "x(n-1)");
    variance_fr = strrep (sprintf ("%.2f", variances(k)), ".", ",");
    title (ax, ["Variance du bruit : ", variance_fr]);
  endfor

  leg = legend (ax, [p3, p4, p1, p2], {"E^+ sans bruit", "E^- sans bruit", ...
                                     "E^+ bruité", "E^- bruité"}, ...
                "orientation", "horizontal", "box", "off", "fontsize", 11);
  set (leg, "units", "normalized");
  pos = get (leg, "position");
  set (leg, "position", [(1-pos(3))/2, 0.025, pos(3), pos(4)]);

  dossier_figures = fullfile (racine, "figures");
  if !isfolder (dossier_figures)
    mkdir (dossier_figures);
  endif
  print (fig, fullfile (dossier_figures, "q1_observations_bruitees_comparaison.png"), "-dpng", "-r160");
  close (fig);

  [axe, cartes_pplus] = grille_bayesienne_2d (references, ref_plus, variances, limite);
  tracer_carte_pplus (nuages, probabilites, references, ref_plus, variances, axe, cartes_pplus, ...
                     fullfile (dossier_figures, "q1_carte_pplus.png"));
  tolerance_frontiere = 0.10;
  tracer_frontieres_bayesiennes (nuages, plus, references, ref_plus, variances, axe, cartes_pplus, ...
                                tolerance_frontiere, ...
                                fullfile (dossier_figures, "q1_frontieres_bayesiennes.png"));

  [axe_zoom, cartes_pplus_zoom] = grille_bayesienne_2d (references, ref_plus, variances, 0.4, 1001);
  tracer_frontieres_bayesiennes (nuages, plus, references, ref_plus, variances, axe_zoom, cartes_pplus_zoom, ...
                                tolerance_frontiere, ...
                                fullfile (dossier_figures, "q1_frontieres_zoom_central.png"), true);
endif
