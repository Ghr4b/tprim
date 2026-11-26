function tracer_canal_3d (c, nuages, plus, C, ref_plus, variances, w_wiener, w_teb, rsb, teb, dossier)
  bleu = [0.26, 0.55, 0.76];
  rouge = [0.81, 0.35, 0.31];
  couleurs = [0.13, 0.16, 0.20; 0.04, 0.47, 0.34; 0.75, 0.30, 0.10];
  noms = {"MAP", "Wiener", "Plan à TEB théorique minimal"};
  titre_c = strrep (sprintf ("c = [%g ; %g ; %g]", c), ".", ",");
  code_c = strrep (sprintf ("%g_%g_%g", c), ".", "p");
  prefixe = fullfile (dossier, ["q1_canal_3d_", code_c]);
  V = numel (variances);

  limite = max (abs (C(:))) + 0.22;
  fig = nouvelle_figure (["Centres sans bruit — ", titre_c], 960, 460);
  vues = [-35, 22; 38, 27];
  titres = {"Même angle que les nuages bruités", "Autre angle de vue"};
  for j = 1:2
    ax = panneau (fig, [0.07+0.48*(j-1), 0.16, 0.38, 0.67]);
    tracer_centres (ax, C, ref_plus, bleu, rouge, bleu, rouge, 6.5);
    axes_3d (ax, limite, vues(j, :));
    title (ax, titres{j}, "fontsize", 13);
  endfor
  leg = axe_legende (fig);
  h = cle (leg, 0.19, "o", bleu, 7, "Centres de E^+");
  set (h, "markerfacecolor", bleu);
  h = cle (leg, 0.56, "o", rouge, 7, "Centres de E^-");
  set (h, "markerfacecolor", rouge);
  enregistrer (fig, [prefixe, "_centres.png"]);

  limite = max (abs ([C, nuages{:}])(:)) + 0.12;
  fig = nouvelle_figure (["Classes en trois dimensions — ", titre_c], 1000, 890);
  for j = 1:V
    ax = panneau (fig, [0.075+0.48*mod(j-1, 2), 0.55-0.42*floor((j-1)/2), 0.37, 0.34]);
    tracer_classes (ax, nuages{j}, plus, C, ref_plus, bleu, rouge, limite);
    titre = strrep (sprintf ("Variance : %.2f", variances(j)), ".", ",");
    title (ax, titre, "fontsize", 13);
  endfor
  legende_classes (fig, bleu, rouge);
  enregistrer (fig, [prefixe, "_classes.png"]);

  % Les trois surfaces sont tracées par leurs intersections avec des plans
  % x(n-2)=constante, dans le même repère et à la même variance.
  limite = ceil (max (abs ([C, nuages{1}])(:)));
  a = linspace (-limite, limite, 171);
  [X, Y] = meshgrid (a, a);
  niveaux = linspace (-limite, limite, 11);
  titre = strrep (sprintf ("Surfaces de décision (par coupes) — variance %.2f", variances(1)), ".", ",");
  fig = nouvelle_figure (titre, 1300, 500);
  for methode = 1:3
    ax = panneau (fig, [0.048+0.325*(methode-1), 0.19, 0.27, 0.63]);
    for z = niveaux
      E = [X(:).'; Y(:).'; z*ones(1, numel(X))];
      if methode == 1
        post = probabilites_bayesiennes (E, C, ref_plus, variances(1));
        score = post(1, :) - post(2, :);
      elseif methode == 2
        score = w_wiener.' * E;
      else
        score = w_teb.' * E;
      endif
      segments = contourc (a, a, reshape (score, size (X)), [0, 0]);
      k = 1;
      while k <= columns (segments)
        n = segments(2, k);
        xy = segments(:, k+1:k+n);
        plot3 (ax, xy(1, :), xy(2, :), z*ones(1, n), "-", ...
               "color", couleurs(methode, :), "linewidth", 2.0);
        k += n+1;
      endwhile
    endfor
    tracer_classes (ax, nuages{1}, plus, C, ref_plus, bleu, rouge, limite);
    title (ax, noms{methode}, "fontsize", 13, "color", couleurs(methode, :));
  endfor
  legende_classes (fig, bleu, rouge);
  enregistrer (fig, [prefixe, "_decisions.png"]);

  fig = nouvelle_figure (["Comparaison du TEB — ", titre_c], 1060, 460);
  styles = {"-o", "--s", "-.^"};
  tailles = [8, 6.5, 5];
  pourcent = 100 * teb;
  positifs = pourcent(pourcent > 0);
  bas = 1e-5;
  if !isempty (positifs)
    bas = 0.6 * min (positifs);
  endif
  pourcent(pourcent == 0) = NaN;
  for j = 1:2
    ax = panneau (fig, [0.10+0.48*(j-1), 0.21, 0.36, 0.60]);
    if j == 1
      x = variances;
      etiquettes = arrayfun (@(v) strrep (sprintf ("%.2f", v), ".", ","), x, "UniformOutput", false);
      y = pourcent(:, 1:V);
      titre = "Variance du bruit";
    else
      x = rsb;
      etiquettes = arrayfun (@(v) sprintf ("%g", v), x, "UniformOutput", false);
      y = pourcent(:, V+1:end);
      titre = "RSB (dB)";
    endif
    set (ax, "yscale", "log", "xtick", x, "xticklabel", etiquettes);
    for m = 1:3
      plot (ax, x, y(m, :), styles{m}, "color", couleurs(m, :), ...
            "markersize", tailles(m), "linewidth", 1.8);
    endfor
    marge_x = 0.035 * (x(end)-x(1));
    xlim (ax, [x(1)-marge_x, x(end)+marge_x]);
    ylim (ax, [bas, 60]);
    ticks = [0.0001, 0.001, 0.01, 0.1, 1, 10];
    noms_ticks = {"0,0001", "0,001", "0,01", "0,1", "1", "10"};
    set (ax, "ytick", ticks(ticks >= bas), "yticklabel", noms_ticks(ticks >= bas));
    grid (ax, "on");
    xlabel (ax, titre);
    ylabel (ax, "TEB mesuré (%)");
  endfor
  leg = axe_legende (fig);
  for m = 1:3
    cle (leg, 0.10+0.24*(m-1), styles{m}, couleurs(m, :), tailles(m), noms{m});
  endfor
  enregistrer (fig, [prefixe, "_teb.png"]);
endfunction

function tracer_classes (ax, X, plus, C, ref_plus, bleu, rouge, limite)
  plot3 (ax, X(1, plus), X(2, plus), X(3, plus), ".", "color", bleu, "markersize", 6);
  plot3 (ax, X(1, !plus), X(2, !plus), X(3, !plus), ".", "color", rouge, "markersize", 6);
  tracer_centres (ax, C, ref_plus, bleu, rouge, "white", "white", 4.5);
  axes_3d (ax, limite, [-35, 22]);
endfunction

function tracer_centres (ax, C, ref_plus, bleu, rouge, face_plus, face_moins, taille)
  plot3 (ax, C(1, ref_plus), C(2, ref_plus), C(3, ref_plus), "o", "color", bleu, ...
         "markerfacecolor", face_plus, "markersize", taille, "linewidth", 1.2);
  plot3 (ax, C(1, !ref_plus), C(2, !ref_plus), C(3, !ref_plus), "o", "color", rouge, ...
         "markerfacecolor", face_moins, "markersize", taille, "linewidth", 1.2);
endfunction

function axes_3d (ax, limite, angles)
  axis (ax, repmat ([-limite, limite], 1, 3));
  daspect (ax, [1, 1, 1]);
  view (ax, angles(1), angles(2));
  pas = max (1, floor (limite/2));
  a = (-ceil (limite/pas):ceil (limite/pas))*pas;
  a = a(abs (a) < limite-0.1);
  set (ax, "xtick", a, "ytick", a, "ztick", a, "gridlinestyle", ":");
  grid (ax, "on");
  xlabel (ax, "x(n)");
  ylabel (ax, "x(n-1)");
  zlabel (ax, "x(n-2)");
endfunction

function fig = nouvelle_figure (titre, largeur, hauteur)
  fig = figure ("visible", "off", "color", "white", "position", [0, 0, largeur, hauteur]);
  annotation (fig, "textbox", [0.05, 0.91, 0.90, 0.08], "string", titre, ...
              "fontsize", 17, "fontweight", "bold", "horizontalalignment", "center", ...
              "fitboxtotext", "off", "edgecolor", "none");
endfunction

function ax = panneau (fig, position)
  ax = axes ("parent", fig, "position", position);
  hold (ax, "on");
  set (ax, "box", "on", "fontsize", 11);
endfunction

function leg = axe_legende (fig)
  leg = axes ("parent", fig, "position", [0.105, 0.035, 0.79, 0.045], ...
              "visible", "off", "xlim", [0, 1], "ylim", [0, 1]);
  hold (leg, "on");
endfunction

function legende_classes (fig, bleu, rouge)
  leg = axe_legende (fig);
  cle (leg, 0.08, ".", bleu, 14, "Observation E^+");
  cle (leg, 0.36, ".", rouge, 14, "Observation E^-");
  cle (leg, 0.65, "o", [0.13, 0.16, 0.20], 7, "Référence sans bruit");
endfunction

function h = cle (ax, x, style, couleur, taille, texte)
  t = x + 0.025;
  if any (style == "-")
    t = x + [0, 0.025, 0.05];
  endif
  h = plot (ax, t, 0.5*ones (size (t)), style, "color", couleur, "markersize", taille, "linewidth", 1.6);
  text (ax, x+0.062, 0.5, texte, "fontsize", 11);
endfunction

function enregistrer (fig, fichier)
  print (fig, fichier, "-dpng", "-r150");
  close (fig);
endfunction
