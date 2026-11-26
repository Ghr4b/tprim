function tracer_carte_pplus (nuages, probabilites, references, ref_plus, variances, axe, cartes_pplus, sortie)
  rouge = [0.74, 0.27, 0.22];
  gris_clair = [0.98, 0.97, 0.95];
  bleu = [0.16, 0.39, 0.65];
  palette = interp1 ([0; 0.5; 1], [rouge; gris_clair; bleu], linspace (0, 1, 257).');

  nb_colonnes = min (2, numel (variances));
  nb_lignes = ceil (numel (variances) / nb_colonnes);
  fig = figure ("visible", "off", "color", "white", ...
                "position", [0, 0, 1010, 440*nb_lignes+60]);
  colormap (fig, palette);
  hauteur_ligne = 0.85 / nb_lignes;

  for k = 1:numel (variances)
    X = nuages{k};
    ligne = floor ((k-1) / nb_colonnes);
    colonne = mod (k-1, nb_colonnes);
    position = [0.09+0.39*colonne, 0.107+(nb_lignes-ligne-1)*hauteur_ligne, ...
                0.315, hauteur_ligne-0.10];
    ax = axes ("parent", fig, "position", position);
    imagesc (ax, axe, axe, cartes_pplus{k}, [0, 1]);
    hold (ax, "on");

    % Chaque pastille est colorée par le P_+ calculé à ses coordonnées exactes.
    scatter (ax, X(1, :), X(2, :), 9, probabilites{k}(1, :).', "filled", ...
             "markeredgecolor", [0.28, 0.27, 0.30], "linewidth", 0.35);

    % Un liseré blanc rend les références lisibles sur les aplats de couleur.
    plot (ax, references(1, ref_plus), references(2, ref_plus), "+", ...
          "color", "white", "markersize", 13, "linewidth", 4.5);
    plot (ax, references(1, ref_plus), references(2, ref_plus), "+", ...
          "color", bleu, "markersize", 11, "linewidth", 1.8);
    plot (ax, references(1, ~ref_plus), references(2, ~ref_plus), "o", ...
          "color", rouge, "markerfacecolor", "white", "markersize", 7, "linewidth", 1.5);

    axis (ax, "image");
    axis (ax, [axe(1), axe(end), axe(1), axe(end)]);
    ticks = linspace (axe(1), axe(end), 5);
    set (ax, "ydir", "normal", "fontsize", 11, "layer", "top", "box", "on", ...
         "xtick", ticks, "ytick", ticks);
    xlabel (ax, "x(n)");
    ylabel (ax, "x(n-1)");
    variance_fr = strrep (sprintf ("%.2f", variances(k)), ".", ",");
    title (ax, ["Variance du bruit : ", variance_fr]);
  end

  % Une seule échelle [0, 1], à côté des quatre panneaux.
  barre = axes ("parent", fig, "position", [0.85, 0.28, 0.022, 0.40]);
  echelle = linspace (0, 1, rows (palette)).';
  imagesc (barre, [0, 1], echelle, [echelle, echelle], [0, 1]);
  axis (barre, [0, 1, 0, 1]);
  set (barre, "ydir", "normal", "yaxislocation", "right", "xtick", [], ...
       "box", "on", "layer", "top", "fontsize", 11, ...
       "ytick", [0, 0.25, 0.5, 0.75, 1], "yticklabel", {"0", "0,25", "0,5", "0,75", "1"});
  ylabel (barre, "P_+ : probabilité de la classe E^+");

  annotation (fig, "textbox", [0.05, 0.922, 0.80, 0.04], ...
              "string", "Probabilité a posteriori P_+", "interpreter", "tex", ...
              "fontsize", 17, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");
  annotation (fig, "textbox", [0.05, 0.005, 0.80, 0.04], ...
              "string", "Pastilles : observations bruitées     + : référence E^+     o : référence E^-", ...
              "interpreter", "tex", "fontsize", 11, "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");

  print (fig, sortie, "-dpng", "-r160");
  close (fig);
end
