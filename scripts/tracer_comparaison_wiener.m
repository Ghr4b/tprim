function tracer_comparaison_wiener (nuages, plus, references, ref_plus, variances, poids_wiener, teb_map, teb_wiener, sortie)
  % Conserver l'échelle des quatre premiers panneaux et adapter celle de la dernière rangée.
  groupes = {1:4, 5:6};
  axes_grille = cell (size (variances));
  cartes_pplus = cell (size (variances));
  for j = 1:numel (groupes)
    cas = groupes{j};
    limite = max (1, ceil (max (abs ([references(:); vec(cell2mat (nuages(cas)))]))));
    [axe, cartes] = grille_bayesienne_2d (references, ref_plus, variances(cas), limite);
    axes_grille(cas) = {axe};
    cartes_pplus(cas) = cartes;
  endfor
  bleu = [0.31, 0.58, 0.78];
  rouge = [0.83, 0.40, 0.35];
  couleur_map = [0.13, 0.16, 0.20];
  couleur_wiener = [0.04, 0.47, 0.34];

  nb_lignes = ceil (numel (variances) / 2);
  % Ajouter une rangée sans réduire la taille des panneaux ni celle de la légende.
  hauteur_base = 985;
  hauteur_figure = round (hauteur_base * (1 + 0.418*(nb_lignes-2)));
  echelle = hauteur_base / hauteur_figure;
  fig = figure ("visible", "off", "color", "white", "position", [0, 0, 1000, hauteur_figure]);

  for k = 1:numel (variances)
    ligne = floor ((k-1) / 2);
    colonne = mod (k-1, 2);
    ax = axes ("parent", fig, "position", ...
               [0.10+0.43*colonne, echelle*(0.108+0.418*(nb_lignes-1-ligne)), 0.36, echelle*0.302]);
    hold (ax, "on");
    X = nuages{k};
    plot (ax, X(1, plus), X(2, plus), ".", "color", bleu, "markersize", 6);
    plot (ax, X(1, ~plus), X(2, ~plus), ".", "color", rouge, "markersize", 6);

    axe = axes_grille{k};
    limite = axe(end);
    contour (ax, axe, axe, 2*cartes_pplus{k}-1, [0, 0], "linecolor", couleur_map, "linewidth", 1.8);
    % w(1) est non nul pour le canal étudié. À la frontière : x(n) = -w(2)/w(1) x(n-1).
    w = poids_wiener(:, k);
    plot (ax, (-w(2)/w(1))*axe, axe, "--", "color", couleur_wiener, "linewidth", 2.3);

    axis (ax, "image");
    axis (ax, [-limite, limite, -limite, limite]);
    ticks = linspace (-limite, limite, 5);
    set (ax, "fontsize", 11, "layer", "top", "box", "on", "xtick", ticks, "ytick", ticks);
    xlabel (ax, "x(n)");
    ylabel (ax, "x(n-1)");
    titre = sprintf ("Variance : %.2f\nTEB : MAP %.2f %%  |  Wiener %.2f %%", ...
                     variances(k), 100*teb_map(k), 100*teb_wiener(k));
    title (ax, strrep (titre, ".", ","), "fontsize", 11);
  endfor

  annotation (fig, "textbox", [0.08, 1-echelle*0.06, 0.87, echelle*0.04], ...
              "string", "Frontières de décision : MAP et Wiener", ...
              "fontsize", 17, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");

  leg = axes ("parent", fig, "position", [0.14, echelle*0.027, 0.76, echelle*0.039], ...
              "visible", "off", "xlim", [0, 1], "ylim", [0, 1]);
  hold (leg, "on");
  plot (leg, 0.005, 0.5, ".", "color", bleu, "markersize", 15);
  text (leg, 0.03, 0.5, "Observation E^+", "fontsize", 11);
  plot (leg, 0.245, 0.5, ".", "color", rouge, "markersize", 15);
  text (leg, 0.27, 0.5, "Observation E^-", "fontsize", 11);
  plot (leg, [0.50, 0.56], [0.5, 0.5], "color", couleur_map, "linewidth", 1.8);
  text (leg, 0.575, 0.5, "Frontière MAP", "fontsize", 11);
  plot (leg, [0.755, 0.815], [0.5, 0.5], "--", "color", couleur_wiener, "linewidth", 2.3);
  text (leg, 0.83, 0.5, "Frontière Wiener", "fontsize", 11);

  print (fig, sortie, "-dpng", "-r160");
  close (fig);
end
