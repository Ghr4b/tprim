function resultat = q1_canal_4d_tsne (c = [1, 0.4, -0.3, 0.2], N = 1000)
  % GNU Octave simule le canal ; scikit-learn calcule les projections t-SNE.
  dossier_scripts = fileparts (mfilename ("fullpath"));
  racine = fileparts (dossier_scripts);
  addpath (racine);
  c = c(:).';
  M = numel (c);
  P = 4;
  assert (M == 4 && isreal (c) && all (isfinite (c)) && c(1) != 0 && c(end) != 0, ...
          "Choisir quatre coefficients réels finis, avec c(0) et c(3) non nuls.");
  assert (isscalar (N) && isreal (N) && isfinite (N) && N > 30 && N == fix (N), ...
          "N doit être un entier supérieur à la perplexité (30).");
  L = M + P - 1;
  variances = [0.05, 0.25, 0.50, 1.00];

  CC = zeros (P, L);
  for r = 1:P
    CC(r, r:r+M-1) = c;
  endfor
  motifs_ref = zeros (L, 2^L);
  for i = 0:2^L-1
    motifs_ref(:, i+1) = 2 * dec2bit (i, L-1) - 1;
  endfor
  references = CC * motifs_ref;
  ref_plus = (motifs_ref(1, :) == 1);

  rng (17, "twister");
  d = 2 * randi ([0, 1], 1, N+L-1) - 1;
  z = randn (size (d));
  indices = (L:L+N-1) - (0:P-1).';
  plus = (d(L:end) == 1);
  assert (any (plus) && any (!plus), "Le nuage doit contenir les deux classes.");
  x0 = filter (c, 1, d);
  nuages = zeros (P, N, numel (variances));
  for j = 1:numel (variances)
    x = x0 + sqrt (variances(j)) * z;
    nuages(:, :, j) = x(indices);
  endfor

  code_c = strrep (sprintf ("%g_%g_%g_%g", c), ".", "p");
  fichier_figure = fullfile (racine, "figures", ["q1_canal_4d_", code_c, "_tsne.png"]);
  fichier_data = [tempname(), ".mat"];
  script_python = fullfile (dossier_scripts, "tracer_canal_4d_tsne.py");
  unwind_protect
    save ("-mat7-binary", fichier_data, "c", "nuages", "plus", "variances");
    commande = sprintf ("python3 %s %s %s", proteger (script_python), ...
                        proteger (fichier_data), proteger (fichier_figure));
    statut = system (commande);
    assert (statut == 0, "Impossible de tracer le t-SNE (Python : scipy, scikit-learn et matplotlib sont requis).");
  unwind_protect_cleanup
    if isfile (fichier_data)
      unlink (fichier_data);
    endif
  end_unwind_protect

  resultat = struct ("CC", CC, "references", references, "ref_plus", ref_plus, ...
                     "nuages", nuages, "plus", plus, "variances", variances, "figure", fichier_figure);
endfunction

function argument = proteger (texte)
  argument = ["'", strrep(texte, "'", "'\"'\"'"), "'"];
endfunction
