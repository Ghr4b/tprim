function P_post = probabilites_bayesiennes (X, references, ref_plus, variance)
  % Une colonne par observation dans X et par motif non bruité dans references.
  % ref_plus indique les motifs de E+. La sortie a deux lignes : P_+, puis P_-.
  assert (isscalar (variance) && isreal (variance) && isfinite (variance) && variance > 0, ...
          "La variance du bruit doit être strictement positive et finie.");
  assert (size (X, 1) == size (references, 1), ...
          "Les observations et les points de référence doivent avoir la même dimension.");
  assert (islogical (ref_plus) && isvector (ref_plus) && ...
          numel (ref_plus) == size (references, 2) && any (ref_plus) && any (~ref_plus), ...
          "Le masque ref_plus doit indiquer la classe de chaque motif (deux classes présentes).");

  % Distances au carré : ligne i = motif i, colonne n = observation n.
  D2 = zeros (size (references, 2), size (X, 2));
  for i = 1:size (references, 2)
    D2(i, :) = sum ((X - references(:, i)).^2, 1);
  end

  % On retire la plus petite distance de chaque colonne avant l'exponentielle.
  poids = exp (-(D2 - min (D2, [], 1)) / (2 * variance));
  scores = [sum(poids(ref_plus, :), 1); sum(poids(~ref_plus, :), 1)];
  P_post = scores ./ sum (scores, 1);
end
