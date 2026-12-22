function [S, info] = lp_smooth(X, varargin)
% LP_SMOOTH  Log-penalty-based multiscale image smoothing.
%
%   Reference implementation of:
%     "Log-Penalty-Based Multiscale Image Smoothing for Edge Preservation
%      and Texture Suppression"
%
%   Single-algorithm implementation: directional wavelet texture response,
%   logarithmic penalty, three pixel spacings {1, 2, 4}, FFT-based ADMM.
%   No ablation switches.
%
%   Usage:
%     S = lp_smooth(image)                    % one image in, one image out
%     S = lp_smooth(image, 'lambda', 0.02)    % override a parameter
%     [S, info] = lp_smooth(image, ...)       % info.RE, info.objective
%
%   Input:
%     image   path to an image file, OR an image matrix (uint8 or double),
%             grayscale or RGB.
%   Output:
%     S       smoothed image, double in [0,1], same size and channels.
%     info    struct: relative image change (RE) and objective (objective)
%             recorded at each iteration.
%
%   Parameters (defaults are the values reported in the paper):
%     'lambda'    smoothing strength.   default 0.01, suggested [0.005, 0.03]
%     'kappa'     gradient sensitivity. default 0.30, suggested [0.15, 0.40]
%     'gamma'     texture gain.         default 3.0,  suggested [2.0, 5.0]
%     'rho'       ADMM penalty.         default 0.5,  suggested [0.2, 0.7]
%     'max_iter'  ADMM iterations.      default 40,   suggested [20, 40]
%
%   All other choices are fixed: wavelet frame filters, direction grouping,
%   variance-based group weighting, logarithmic penalty, and spacings
%   {1, 2, 4}. Periodic boundary conditions are used by the FFT updates.
%
%   Dependencies: MATLAB, Image Processing Toolbox, and Statistics and
%   Machine Learning Toolbox (for prctile).
%   Authors: Jianwu Long, Hao Luo, Shaoyi Wang (CQUT).

    % ---------- parameters ----------
    p = inputParser;
    addParameter(p, 'lambda',   0.01, @(x) isscalar(x) && x > 0);
    addParameter(p, 'kappa',    0.30, @(x) isscalar(x) && x > 0);
    addParameter(p, 'gamma',    3.0,  @(x) isscalar(x) && x >= 0);
    addParameter(p, 'rho',      0.5,  @(x) isscalar(x) && x > 0);
    addParameter(p, 'max_iter', 40,   @(x) isscalar(x) && x >= 1);
    parse(p, varargin{:});
    o = p.Results;

    % ---------- input image ----------
    if ischar(X) || isstring(X)
        X = im2double(imread(char(X)));
    elseif ~isa(X, 'double')
        X = im2double(X);
    end
    if ndims(X) ~= 2 && ndims(X) ~= 3
        error('lp_smooth:InvalidInput', 'Input must be a grayscale or RGB image.');
    end
    if size(X, 3) ~= 1 && size(X, 3) ~= 3
        error('lp_smooth:InvalidInput', 'Input must have one or three channels.');
    end

    % Fixed algorithm configuration.
    scales = [1, 2, 4];
    num_scales = numel(scales);
    [rows, cols, cha] = size(X);

    % ---------- 1. directional-grouped wavelet texture response ----------
    TF = make_tight_frame_filters();
    R_prior = compute_texture_response(X, TF, 3);

    % ---------- 2. ADMM initialization ----------
    S = X;
    R_aligned = zeros(rows, cols);
    dx = cell(1, num_scales);
    dy = cell(1, num_scales);
    zx = cell(1, num_scales);   % scaled multipliers z/rho
    zy = cell(1, num_scales);
    Denormin = ones(rows, cols);

    for s = 1:num_scales
        k = scales(s);
        dx{s} = zeros(rows, cols, cha);
        dy{s} = zeros(rows, cols, cha);
        zx{s} = zeros(rows, cols, cha);
        zy{s} = zeros(rows, cols, cha);
        % Fourier symbols of forward differences (x and y directions).
        otfDx = 1 - exp(2i*pi*k*(0:cols-1)/cols);
        otfDy = 1 - exp(2i*pi*k*(0:rows-1)'/rows);
        Denormin = Denormin + o.rho * (abs(otfDx).^2 + abs(otfDy).^2);
    end
    if cha > 1
        Denormin = repmat(Denormin, [1, 1, cha]);
    end

    fftX = fft2(X);
    ComputeGrad = @(im, k, d) im - circshift(im, -k, d);   % u(p) - u(p+k)
    ComputeDiv  = @(v,  k, d) v  - circshift(v,   k, d);   % v(p) - v(p-k)

    record = nargout > 1;
    if record
        RE_log = zeros(o.max_iter, 1);
        E_log  = zeros(o.max_iter, 1);
    end

    % ---------- 3. reweighted ADMM iterations ----------
    for iter = 1:o.max_iter
        S_prev = S;

        % u-update in the Fourier domain.
        rhs_sum = zeros(size(S));
        for s = 1:num_scales
            k = scales(s);
            rhs_sum = rhs_sum + ComputeDiv(dx{s} - zx{s}, k, 2) ...
                              + ComputeDiv(dy{s} - zy{s}, k, 1);
        end
        fftS = (fftX + fft2(o.rho * rhs_sum)) ./ Denormin;
        S = real(ifft2(fftS));

        % Spatial weights: guided texture response, fixed after iter 1.
        if iter == 1
            R_aligned = imguidedfilter(R_prior, rgb2gray_custom(S), ...
                'NeighborhoodSize', [3 3], 'DegreeOfSmoothing', 1e-3);
            R_aligned = min(1, max(0, R_aligned));
        end

        % b-update (closed-form proximal operator) and dual update.
        for s = 1:num_scales
            k = scales(s);
            gx = ComputeGrad(S, k, 2);
            gy = ComputeGrad(S, k, 1);
            gm = sqrt(sum(gx.^2, 3) + sum(gy.^2, 3));
            W = exp(-gm / o.kappa) .* (1 + o.gamma * R_aligned);
            alpha = (o.lambda / o.rho) * W;
            if cha > 1
                alpha = repmat(alpha, [1, 1, cha]);
            end

            dx{s} = lp_prox_log(gx + zx{s}, alpha);
            dy{s} = lp_prox_log(gy + zy{s}, alpha);
            zx{s} = zx{s} + gx - dx{s};
            zy{s} = zy{s} + gy - dy{s};
        end

        if record
            RE_log(iter) = norm(S(:) - S_prev(:)) / (norm(S_prev(:)) + eps);
            E_log(iter)  = compute_objective(X, S, o.lambda, o.gamma, ...
                                             R_aligned, o.kappa, scales);
        end
    end

    % Keep the returned image in the display range [0,1].
    S = min(1, max(0, S));

    if record
        info = struct('RE', RE_log, 'objective', E_log, 'params', o);
    end
end

% ===================== proximal operator of mu*log(1+|t|) =====================
function b = lp_prox_log(v, mu)
% Global minimizer of mu*log(1+|b|) + (b-v)^2/2, componentwise.
% Ties are resolved at zero. mu >= 0, v can be an array; mu broadcasts.
    a = abs(v);
    half = (a + 1) / 2;
    discriminant = half.^2 - mu;
    candidate = max(0, (a - 1) / 2 + sqrt(max(discriminant, 0)));
    % f(candidate) - f(0), where f(x) = mu*log(1+x) + (x-a)^2/2.
    objective_change = mu .* log1p(candidate) + candidate .* (candidate / 2 - a);
    use_candidate = discriminant > 0 & candidate > 0 & objective_change < 0;
    b = sign(v) .* candidate .* use_candidate;
end

% ===================== objective value =====================
function E = compute_objective(X, S, lambda, gamma, R_aligned, kappa, scales)
    fidelity = 0.5 * norm(S(:) - X(:))^2;
    reg = 0;
    for k = scales
        gx = S - circshift(S, -k, 2);
        gy = S - circshift(S, -k, 1);
        gm = sqrt(sum(gx.^2, 3) + sum(gy.^2, 3));
        W = exp(-gm / kappa) .* (1 + gamma * R_aligned);
        % Logarithmic penalty per direction and per color channel.
        phi = sum(log1p(abs(gx)) + log1p(abs(gy)), 3);
        reg = reg + sum(W(:) .* phi(:));
    end
    E = fidelity + lambda * reg;
end

% ===================== tight-frame filter bank =====================
function filters = make_tight_frame_filters()
% 3x3 tight-frame (9-filter) bank from three 1-D filters.
% Index map: 1 = lowpass; 2,3 = horizontal group;
%            4,7 = vertical group; 5,6,8,9 = diagonal group.
    a1 = [1, 2, 1] / 4;
    a2 = [sqrt(2), 0, -sqrt(2)] / 4;
    a3 = [-1, 2, -1] / 4;
    vecs = {a1, a2, a3};
    filters = cell(1, 9);
    idx = 1;
    for i = 1:3
        for j = 1:3
            filters{idx} = vecs{i}' * vecs{j};
            idx = idx + 1;
        end
    end
end

% ===================== multiscale directional texture response =====================
function R = compute_texture_response(I, filters, levels)
    if size(I, 3) > 1
        Ig = rgb2gray_custom(I);
    else
        Ig = I;
    end
    [rows, cols] = size(Ig);
    R_acc = zeros(rows, cols);
    for l = 1:levels
        sc = 1 / (2^(l-1));
        if l == 1
            cur = Ig;
        else
            cur = imresize(Ig, sc, 'bicubic');
        end
        Rs = compute_single_scale_rwdr(cur, filters);
        if l == 1
            Rr = Rs;
        else
            Rr = imresize(Rs, [rows, cols], 'bicubic');
        end
        R_acc = max(R_acc, Rr);
    end
    R = R_acc;
end

function R = compute_single_scale_rwdr(img, filters)
    sigma = 2.0;
    eps0 = 1e-5;
    [rows, cols] = size(img);
    nf = length(filters);
    C = zeros(rows, cols, nf);
    for k = 1:nf
        C(:, :, k) = imfilter(img, filters{k}, 'symmetric');
    end
    idx_H = [2, 3];
    idx_V = [4, 7];
    idx_D = [5, 6, 8, 9];

    EH = imgaussfilt(sum(abs(C(:, :, idx_H)), 3), sigma);
    EV = imgaussfilt(sum(abs(C(:, :, idx_V)), 3), sigma);
    ED = imgaussfilt(sum(abs(C(:, :, idx_D)), 3), sigma);
    WH = abs(imgaussfilt(sum(C(:, :, idx_H), 3), sigma));
    WV = abs(imgaussfilt(sum(C(:, :, idx_V), 3), sigma));
    WD = abs(imgaussfilt(sum(C(:, :, idx_D), 3), sigma));

    % Structural confidence from the variance of the three group energies.
    ge = cat(3, EH, EV, ED);
    am = var(ge, 1, 3);
    amin = prctile(am(:), 5);
    amax = prctile(am(:), 95);
    an = (am - amin) / (amax - amin + 1e-6);
    an = max(0, min(1, an));

    % Adaptive softmax weights over normalized group energies.
    se = EH + EV + ED + eps0;
    T = exp(-an);
    eH = exp((EH ./ se) ./ T);
    eV = exp((EV ./ se) ./ T);
    eD = exp((ED ./ se) ./ T);
    es = eH + eV + eD + eps0;
    wH = eH ./ es;
    wV = eV ./ es;
    wD = eD ./ es;

    R = (wH .* EH + wV .* EV + wD .* ED) ./ ...
        (wH .* WH + wV .* WV + wD .* WD + eps0);

    % Robust normalization to [0,1] and mild smoothing.
    sp = R(1:10:end);
    mx = prctile(sp(:), 99);
    mn = min(sp(:));
    if mx <= mn
        mx = mn + 1e-6;
    end
    R = max(mn, min(R, mx));
    R = (R - mn) / (mx - mn);
    R = imgaussfilt(R, 0.8);
end

function g = rgb2gray_custom(I)
    if size(I, 3) == 3
        g = 0.2989 * I(:, :, 1) + 0.5870 * I(:, :, 2) + 0.1140 * I(:, :, 3);
    else
        g = I;
    end
end
