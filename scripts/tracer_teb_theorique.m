function tracer_teb_theorique (risque, alpha_wiener, alpha_teb, sortie)
  bornes = [min(alpha_wiener, alpha_teb)-0.08, max(alpha_wiener, alpha_teb)+0.08];
  pentes = linspace (bornes(1), bornes(2), 401);
  teb = 100 * arrayfun (risque, atan (pentes));
  bleu = [0.17, 0.33, 0.55];
  vert = [0.04, 0.47, 0.34];
  orange = [0.75, 0.30, 0.10];

  fig = figure ("visible", "off", "color", "white", "position", [0, 0, 760, 465]);
  ax = axes ("parent", fig, "position", [0.13, 0.16, 0.83, 0.74]);
  hold (ax, "on");
  courbe = plot (ax, pentes, teb, "color", bleu, "linewidth", 2);
  pw = plot (ax, alpha_wiener, 100*risque(atan(alpha_wiener)), "s", ...
             "color", vert, "markerfacecolor", vert, "markersize", 8);
  pt = plot (ax, alpha_teb, 100*risque(atan(alpha_teb)), "o", ...
             "color", orange, "markerfacecolor", orange, "markersize", 8);
  xlim (ax, bornes);
  set (ax, "box", "on", "fontsize", 11);
  grid (ax, "on");
  xlabel (ax, 'Paramètre \alpha de la droite x(n) = \alpha x(n-1)');
  ylabel (ax, "TEB théorique (%)");
  title (ax, "Recherche du TEB minimal (variance : 0,05)", "fontsize", 14);
  legend (ax, [courbe, pw, pt], {"TEB prévu par le modèle", "Wiener", "Minimum"}, ...
          "location", "northwest", "fontsize", 11);
  print (fig, sortie, "-dpng", "-r160");
  close (fig);
end
