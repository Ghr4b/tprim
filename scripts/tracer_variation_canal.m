function tracer_variation_canal (canaux, nuages, plus, references, ref_plus, variances, ...
                                 normales, rsb_db, teb, dossier)
  bleu = [0.31, 0.58, 0.78];
  rouge = [0.83, 0.40, 0.35];
  encre = [0.13, 0.16, 0.20];
  vert = [0.04, 0.47, 0.34];
  orange = [0.75, 0.30, 0.10];
  couleurs = [encre; vert; orange];
  styles = {"-", "--", "-."};
  V = numel (variances);
  limite = ceil (max (abs ([vec(cell2mat (nuages(:).')); vec(cell2mat (references))])));

  for k = 1:rows (canaux)
    titre = [titre_canal(canaux(k, :)), " : classes et frontières de décision"];
    fig = nouvelle_figure (titre, V, 440);
    C = references{k};
    [axe, cartes] = grille_bayesienne_2d (C, ref_plus, variances, limite, 401);
    C_plus = C(:, ref_plus);
    communes = ismember (C_plus.', C(:, !ref_plus).', "rows");
    for j = 1:V
      sous_titre = strrep (sprintf ("Variance : %.2f", variances(j)), ".", ",");
      ax = panneau (fig, sous_titre, j, V);
      X = nuages{k, j};
      plot (ax, X(1, plus), X(2, plus), ".", "color", bleu, "markersize", 6);
      plot (ax, X(1, !plus), X(2, !plus), ".", "color", rouge, "markersize", 6);
      for i = 1:2
        w = normales(:, i, j, k);
        XY = [-w(2); w(1)] / norm (w) * (2*limite*[-1, 1]);
        plot (ax, XY(1, :), XY(2, :), styles{i+1}, "color", couleurs(i+1, :), "linewidth", 2);
      endfor
      contour (ax, axe, axe, 2*cartes{j}-1, [0, 0], "linecolor", encre, "linewidth", 1.8);
      plot (ax, C(1, ref_plus), C(2, ref_plus), "o", "color", bleu, ...
            "markerfacecolor", "white", "markersize", 7, "linewidth", 1.8);
      plot (ax, C(1, !ref_plus), C(2, !ref_plus), "o", "color", rouge, ...
            "markerfacecolor", "white", "markersize", 7, "linewidth", 1.8);
      if any (communes)
        plot (ax, C_plus(1, communes), C_plus(2, communes), "d", "color", encre, ...
              "markerfacecolor", encre, "markersize", 7);
      endif
      axis (ax, "image");
      axis (ax, [-limite, limite, -limite, limite]);
      if j > 2*(ceil (V/2)-1)
        xlabel (ax, "x(n)");
      endif
      ylabel (ax, "x(n-1)");
    endfor
    leg = axe_legende (fig);
    cle (leg, 0.00, 0.78, "Observation E^+", ".", bleu, 14);
    cle (leg, 0.25, 0.78, "Observation E^-", ".", rouge, 14);
    cle (leg, 0.49, 0.78, "Référence sans bruit", "o", encre, 7);
    if any (communes)
      cle (leg, 0.76, 0.78, "Référence commune", "d", encre, 7);
    endif
    cle (leg, 0.00, 0.25, "Frontière MAP", styles{1}, encre, 7);
    cle (leg, 0.25, 0.25, "Wiener", styles{2}, vert, 7);
    cle (leg, 0.49, 0.25, "Droite à TEB théorique minimal", styles{3}, orange, 7);
    code_canal = strrep (sprintf ("%g_%g", canaux(k, :)), ".", "p");
    fichier = sprintf ("q1_geometrie_canal_%s_4_variances.png", code_canal);
    print (fig, fullfile (dossier, fichier), "-dpng", "-r160");
    close (fig);
  endfor

  etiquettes_v = arrayfun (@(v) strrep (sprintf ("%.2f", v), ".", ","), variances, "UniformOutput", false);
  etiquettes_rsb = arrayfun (@(v) sprintf ("%g", v), rsb_db, "UniformOutput", false);
  tracer_teb (canaux, rsb_db, etiquettes_rsb, teb(:, V+1:end, :), couleurs, ...
              "RSB (dB)", "TEB en fonction du RSB", fullfile (dossier, "q1_teb_rsb_4_canaux_avec_1_2.png"));
  tracer_teb (canaux, variances, etiquettes_v, teb(:, 1:V, :), couleurs, ...
              "Variance du bruit", "TEB en fonction de la variance du bruit", ...
              fullfile (dossier, "q1_teb_variance_4_canaux_avec_1_2.png"));
end

function tracer_teb (canaux, x, etiquettes_x, teb, couleurs, label_x, titre, sortie)
  K = rows (canaux);
  fig = nouvelle_figure (titre, K, 360);
  styles = {"-o", "--s", "-.^"};
  tailles = [9, 7, 5];
  % Un TEB mesuré nul ne peut pas figurer sur un axe logarithmique.
  pourcent = 100 * teb;
  bas = 0.6 * min (pourcent(pourcent > 0));
  pourcent(pourcent == 0) = NaN;
  ticks = [0.0001, 0.001, 0.01, 0.1, 1, 10];
  noms = {"0,0001", "0,001", "0,01", "0,1", "1", "10"};
  marge_x = 0.035 * (max (x) - min (x));
  for k = 1:K
    ax = panneau (fig, titre_canal (canaux(k, :)), k, K);
    set (ax, "yscale", "log", "xtick", x, "xticklabel", etiquettes_x);
    for i = 1:3
      plot (ax, x, pourcent(i, :, k), styles{i}, "color", couleurs(i, :), ...
            "markersize", tailles(i), "linewidth", 1.8);
    endfor
    xlim (ax, [min(x)-marge_x, max(x)+marge_x]);
    ylim (ax, [bas, 50]);
    set (ax, "ytick", ticks(ticks >= bas), "yticklabel", noms(ticks >= bas));
    grid (ax, "on");
    if k > 2*(ceil (K/2)-1)
      xlabel (ax, label_x);
    endif
    ylabel (ax, "TEB mesuré (%)");
  endfor
  leg = axe_legende (fig);
  cle (leg, 0.14, 0.5, "MAP", styles{1}, couleurs(1, :), tailles(1));
  cle (leg, 0.36, 0.5, "Wiener", styles{2}, couleurs(2, :), tailles(2));
  cle (leg, 0.58, 0.5, "Droite à TEB théorique minimal", styles{3}, couleurs(3, :), tailles(3));
  print (fig, sortie, "-dpng", "-r160");
  close (fig);
end

function fig = nouvelle_figure (titre, K, hauteur_panneau)
  hauteur = hauteur_panneau*ceil (K/2) + 60;
  fig = figure ("visible", "off", "color", "white", "position", [0, 0, 1080, hauteur]);
  annotation (fig, "textbox", [0.05, 0.938, 0.90, 0.051], "string", titre, ...
              "fontsize", 17, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");
end

function ax = panneau (fig, titre, k, K)
  rangees = ceil (K/2);
  ligne = floor ((k-1)/2);
  colonne = mod (k-1, 2);
  y = 0.14 + (rangees-1-ligne)*0.8/rangees;
  ax = axes ("parent", fig, "position", [0.10+0.48*colonne, y, 0.36, 0.68/rangees]);
  hold (ax, "on");
  set (ax, "box", "on", "layer", "top", "fontsize", 11);
  title (ax, titre, "fontsize", 13);
end

function titre = titre_canal (c)
  titre = strrep (sprintf ("c = [%g ; %g]", c), ".", ",");
end

function leg = axe_legende (fig)
  leg = axes ("parent", fig, "position", [0.12, 0.023, 0.78, 0.064], ...
              "visible", "off", "xlim", [0, 1], "ylim", [0, 1]);
  hold (leg, "on");
end

function cle (ax, x, y, texte, style, couleur, taille)
  if any (style == "-")
    t = x + [0, 0.025, 0.05];
  else
    t = x + 0.025;
  endif
  h = plot (ax, t, y*ones (size (t)), style, "color", couleur, "markersize", taille, "linewidth", 1.6);
  if strcmp (style, "d")
    set (h, "markerfacecolor", couleur);
  endif
  text (ax, x+0.062, y, texte, "fontsize", 11);
end
