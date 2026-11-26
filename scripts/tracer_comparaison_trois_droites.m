function tracer_comparaison_trois_droites (X, plus, normales, seuils, sortie)
  bleu = [0.31, 0.58, 0.78];
  rouge = [0.83, 0.40, 0.35];
  couleurs = [0.13, 0.16, 0.20; 0.04, 0.47, 0.34; 0.75, 0.30, 0.10];
  styles = {"-", "--", "-."};
  portee = ceil (max (abs (X(:))));
  gros_plan = [0.25, 1.35, 0.85, 1.95];
  limites = [[-portee, portee, -portee, portee]; gros_plan];
  positions = [0.07, 0.19, 0.4, 0.67; 0.55, 0.19, 0.4, 0.67];
  titres = {"Nuage de 1 000 observations", "Zoom sur la zone encadrée"};

  fig = figure ("visible", "off", "color", "white", "position", [0, 0, 1080, 555]);
  for p = 1:2
    ax = axes ("parent", fig, "position", positions(p, :));
    hold (ax, "on");
    plot (ax, X(1, plus), X(2, plus), ".", "color", bleu, "markersize", 7);
    plot (ax, X(1, !plus), X(2, !plus), ".", "color", rouge, "markersize", 7);
    for i = 1:3
      w = normales(:, i);
      XY = [-w(2); w(1)] * (2 * portee * [-1, 1]) + w * seuils(i);
      plot (ax, XY(1, :), XY(2, :), styles{i}, "color", couleurs(i, :), "linewidth", 2);
    endfor
    if p == 1
      plot (ax, gros_plan([1, 2, 2, 1, 1]), gros_plan([3, 3, 4, 4, 3]), ":", ...
            "color", [0.47, 0.50, 0.53], "linewidth", 1.4);
    endif
    axis (ax, "equal");
    axis (ax, limites(p, :));
    set (ax, "box", "on", "layer", "top", "fontsize", 11);
    xlabel (ax, "x(n)");
    ylabel (ax, "x(n-1)");
    title (ax, titres{p}, "fontsize", 13);
  endfor

  annotation (fig, "textbox", [0.05, 0.92, 0.90, 0.055], ...
              "string", "Les trois droites de décision (variance : 0,05)", ...
              "fontsize", 16, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");
  leg = axes ("parent", fig, "position", [0.18, 0.045, 0.72, 0.043], ...
              "visible", "off", "xlim", [0, 1], "ylim", [0, 1]);
  hold (leg, "on");
  plot (leg, 0.02, 0.5, ".", "color", bleu, "markersize", 15);
  text (leg, 0.04, 0.5, "E^+", "fontsize", 11);
  plot (leg, 0.13, 0.5, ".", "color", rouge, "markersize", 15);
  text (leg, 0.15, 0.5, "E^-", "fontsize", 11);
  etiquettes = {"Géométrique", "Wiener", "TEB théorique minimal"};
  debuts = [0.25, 0.49, 0.67];
  for i = 1:3
    plot (leg, debuts(i)+[0, 0.045], [0.5, 0.5], styles{i}, ...
          "color", couleurs(i, :), "linewidth", 2);
    text (leg, debuts(i)+0.058, 0.5, etiquettes{i}, "fontsize", 11);
  endfor

  print (fig, sortie, "-dpng", "-r160");
  close (fig);
end
