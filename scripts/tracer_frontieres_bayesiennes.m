function tracer_frontieres_bayesiennes (nuages, plus, references, ref_plus, variances, axe, cartes_pplus, tolerance, sortie, zoom_central = false)
  bleu = [0.12, 0.30, 0.52];
  rouge = [0.68, 0.19, 0.15];
  gris = [0.72, 0.75, 0.80];
  palette = [0.99, 0.93, 0.92; gris; 0.91, 0.95, 0.99];
  contour_noir = [0.13, 0.16, 0.20];
  points_bleus = [0.29, 0.56, 0.75];
  points_rouges = [0.82, 0.39, 0.34];
  nb_colonnes = min (2, numel (variances));
  nb_lignes = ceil (numel (variances) / nb_colonnes);
  hauteur_ligne = 0.84 / nb_lignes;
  fig = figure ("visible", "off", "color", "white", ...
                "position", [0, 0, 1000, 435*nb_lignes+60]);

  for k = 1:numel (variances)
    ligne = floor ((k-1) / nb_colonnes);
    colonne = mod (k-1, nb_colonnes);
    ax = axes ("parent", fig, "position", ...
               [0.10+0.43*colonne, 0.115+(nb_lignes-ligne-1)*hauteur_ligne, ...
                0.36, hauteur_ligne-0.10]);
    hold (ax, "on");

    % P_+ - P_- = 2 P_+ - 1. La bande grise montre les points retenus.
    ecart = 2 * cartes_pplus{k} - 1;
    quasi_egalite = abs (ecart) < tolerance;
    regions = 1 + 2 * (ecart >= 0);
    regions(quasi_egalite) = 2;
    image (ax, axe, axe, ind2rgb (regions, palette));

    if !zoom_central
      X = nuages{k};
      plot (ax, X(1, plus), X(2, plus), ".", "color", points_bleus, "markersize", 6);
      plot (ax, X(1, ~plus), X(2, ~plus), ".", "color", points_rouges, "markersize", 6);
      plot (ax, references(1, ref_plus), references(2, ref_plus), "+", ...
            "color", bleu, "markersize", 10, "linewidth", 2);
      plot (ax, references(1, ~ref_plus), references(2, ~ref_plus), "o", ...
            "color", rouge, "markerfacecolor", "white", "markersize", 7, "linewidth", 1.5);

      % Le niveau zéro est interpolé entre les points voisins de la grille.
      contour (ax, axe, axe, ecart, [0, 0], "linecolor", contour_noir, "linewidth", 1.6);
    endif

    axis (ax, "image");
    axis (ax, [axe(1), axe(end), axe(1), axe(end)]);
    ticks = linspace (axe(1), axe(end), 5);
    set (ax, "ydir", "normal", "fontsize", 11, "layer", "top", "box", "on", ...
         "xtick", ticks, "ytick", ticks);
    if zoom_central
      graduations = arrayfun (@(x) strrep (sprintf ("%g", x), ".", ","), ticks, "uniformoutput", false);
      set (ax, "xticklabel", graduations, "yticklabel", graduations);
    endif
    xlabel (ax, "x(n)");
    ylabel (ax, "x(n-1)");
    variance_fr = strrep (sprintf ("%.2f", variances(k)), ".", ",");
    title (ax, ["Variance du bruit : ", variance_fr]);
  end

  titre = "Frontière de décision bayésienne";
  if zoom_central
    titre = "Agrandissement central de la zone de quasi-égalité";
  endif
  annotation (fig, "textbox", [0.08, 0.93, 0.87, 0.04], "string", titre, ...
              "fontsize", 17, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");

  leg = axes ("parent", fig, "position", [0.14, 0.027, 0.76, 0.039], ...
              "visible", "off", "xlim", [0, 1], "ylim", [0, 1]);
  hold (leg, "on");
  if zoom_central
    seuils = (1 + [-tolerance, tolerance]) / 2;
    plage = strrep (sprintf ("%.2f < P_+ < %.2f", seuils), ".", ",");
    patch (leg, [0.345, 0.39, 0.39, 0.345], [0.30, 0.30, 0.70, 0.70], gris, "edgecolor", "none");
    text (leg, 0.405, 0.5, ["Zone de quasi-égalité : ", plage], "fontsize", 11);
    resolution = "-r200";
  else
    plot (leg, 0.02, 0.5, ".", "color", points_bleus, "markersize", 15);
    text (leg, 0.05, 0.5, "Observation E^+", "fontsize", 11);
    plot (leg, 0.27, 0.5, ".", "color", points_rouges, "markersize", 15);
    text (leg, 0.30, 0.5, "Observation E^-", "fontsize", 11);
    patch (leg, [0.51, 0.555, 0.555, 0.51], [0.30, 0.30, 0.70, 0.70], gris, "edgecolor", "none");
    text (leg, 0.57, 0.5, "Quasi-égalité", "fontsize", 11);
    plot (leg, [0.755, 0.80], [0.5, 0.5], "color", contour_noir, "linewidth", 1.6);
    text (leg, 0.815, 0.5, "Frontière MAP", "fontsize", 11);
    resolution = "-r160";
  endif

  print (fig, sortie, "-dpng", resolution);
  close (fig);
end
