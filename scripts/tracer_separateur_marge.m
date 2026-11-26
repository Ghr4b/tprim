function tracer_separateur_marge (X, plus, w_marge, a_plus, a_moins, w_wiener, sortie)
  bleu = [0.31, 0.58, 0.78];
  rouge = [0.83, 0.40, 0.35];
  encre = [0.13, 0.16, 0.20];
  vert = [0.04, 0.47, 0.34];
  gris = [0.40, 0.43, 0.48];
  seuil = (a_plus + a_moins) / 2;
  u = [-w_marge(2); w_marge(1)];
  u_wiener = [-w_wiener(2); w_wiener(1)];
  R = [u.'; w_marge.'];
  scores = w_marge.' * X;
  contact = (plus & abs (scores-a_plus) < 1e-6) | (!plus & abs (scores-a_moins) < 1e-6);

  fig = figure ("visible", "off", "color", "white", "position", [0, 0, 1180, 565]);
  ax = axes ("parent", fig, "position", [0.075, 0.19, 0.39, 0.67]);
  hold (ax, "on");
  portee = max (1, ceil (max (abs (X(:)))));
  s = 2*portee*[-1, 1];
  polygone = u * s([1, 2, 2, 1]) + w_marge * [a_moins, a_moins, a_plus, a_plus];
  patch (ax, polygone(1, :), polygone(2, :), [0.90, 0.92, 0.95], "edgecolor", "none");
  plot (ax, X(1, plus), X(2, plus), ".", "color", bleu, "markersize", 7);
  plot (ax, X(1, !plus), X(2, !plus), ".", "color", rouge, "markersize", 7);
  tracer_droite (ax, u*s + w_marge*a_plus, ":", gris, 1.3);
  tracer_droite (ax, u*s + w_marge*a_moins, ":", gris, 1.3);
  tracer_droite (ax, u_wiener*s, "--", vert, 2);
  tracer_droite (ax, u*s + w_marge*seuil, "-", encre, 2);
  plot (ax, X(1, contact), X(2, contact), "o", "color", encre, "markersize", 8, "linewidth", 1.1);
  axis (ax, "equal");
  axis (ax, [-portee, portee, -portee, portee]);
  set (ax, "box", "on", "layer", "top", "fontsize", 11);
  xlabel (ax, "x(n)");
  ylabel (ax, "x(n-1)");
  title (ax, "Nuage de 1 000 observations", "fontsize", 13);

  ax = axes ("parent", fig, "position", [0.53, 0.19, 0.41, 0.67]);
  hold (ax, "on");
  Y = R * X;
  bornes_u = [min(Y(1, contact))-0.25, max(Y(1, contact))+0.25];
  bornes_v = [a_moins-0.18, a_plus+0.18];
  patch (ax, bornes_u([1, 2, 2, 1]), [a_moins, a_moins, a_plus, a_plus], ...
         [0.90, 0.92, 0.95], "edgecolor", "none");
  plot (ax, Y(1, plus), Y(2, plus), ".", "color", bleu, "markersize", 9);
  plot (ax, Y(1, !plus), Y(2, !plus), ".", "color", rouge, "markersize", 9);
  tracer_droite (ax, [bornes_u; a_plus, a_plus], ":", gris, 1.6);
  tracer_droite (ax, [bornes_u; a_moins, a_moins], ":", gris, 1.6);
  tracer_droite (ax, R*u_wiener*s, "--", vert, 2);
  tracer_droite (ax, [bornes_u; seuil, seuil], "-", encre, 2);
  plot (ax, Y(1, contact), Y(2, contact), "o", "color", encre, "markersize", 10, "linewidth", 1.35);
  axis (ax, [bornes_u, bornes_v]);
  set (ax, "box", "on", "layer", "top", "fontsize", 11);
  xlabel (ax, "Coordonnée parallèle à la droite");
  ylabel (ax, "Projection sur la normale");
  title (ax, "Zoom dans le repère de la droite proposée", "fontsize", 13);

  annotation (fig, "textbox", [0.05, 0.92, 0.90, 0.055], ...
              "string", "Séparateur à marge maximale et droite de Wiener (variance : 0,05)", ...
              "fontsize", 16, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");
  leg = axes ("parent", fig, "position", [0.12, 0.045, 0.84, 0.043], ...
              "visible", "off", "xlim", [0, 1], "ylim", [0, 1]);
  hold (leg, "on");
  plot (leg, 0.00, 0.5, ".", "color", bleu, "markersize", 15);
  text (leg, 0.016, 0.5, "E^+", "fontsize", 11);
  plot (leg, 0.10, 0.5, ".", "color", rouge, "markersize", 15);
  text (leg, 0.116, 0.5, "E^-", "fontsize", 11);
  plot (leg, [0.20, 0.245], [0.5, 0.5], "-", "color", encre, "linewidth", 2);
  text (leg, 0.257, 0.5, "Droite proposée", "fontsize", 11);
  plot (leg, [0.42, 0.465], [0.5, 0.5], "--", "color", vert, "linewidth", 2);
  text (leg, 0.477, 0.5, "Wiener", "fontsize", 11);
  plot (leg, [0.59, 0.635], [0.5, 0.5], ":", "color", gris, "linewidth", 1.6);
  text (leg, 0.647, 0.5, "Droites d'appui", "fontsize", 11);
  plot (leg, 0.83, 0.5, "o", "color", encre, "markersize", 7);
  text (leg, 0.845, 0.5, "Points de contact", "fontsize", 11);

  print (fig, sortie, "-dpng", "-r160");
  close (fig);
end

function tracer_droite (ax, XY, style, couleur, epaisseur)
  plot (ax, XY(1, :), XY(2, :), style, "color", couleur, "linewidth", epaisseur);
end
