function [axe, cartes_pplus] = grille_bayesienne_2d (references, ref_plus, variances, limite, nb_points = 641)
  axe = linspace (-limite, limite, nb_points);
  [G1, G2] = meshgrid (axe, axe);
  grille = [G1(:).'; G2(:).'];
  cartes_pplus = cell (size (variances));
  for k = 1:numel (variances)
    P_grille = probabilites_bayesiennes (grille, references, ref_plus, variances(k));
    cartes_pplus{k} = reshape (P_grille(1, :), size (G1));
  end
end
