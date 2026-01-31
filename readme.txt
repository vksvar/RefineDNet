%% (a) Reconstruction Consistency Loss %%
L_rec = mean((J_refined - J_coarse).^2,'all');

%% (b) Structure Preservation (Gradient Loss) %%
function Lg = gradientLoss(I, J)

[GxI,GyI] = imgradientxy(I);
[GxJ,GyJ] = imgradientxy(J);

Lg = mean((GxI - GxJ).^2 + (GyI - GyJ).^2,'all');
end

%% (c) Smoothness Prior %%
function Ls = smoothnessLoss(J)

[Gx,Gy] = imgradientxy(J);
Ls = mean(abs(Gx) + abs(Gy),'all');
end

%% Total Weak Loss %%
L = L_rec + 0.1 * Lg + 0.01 * Ls;