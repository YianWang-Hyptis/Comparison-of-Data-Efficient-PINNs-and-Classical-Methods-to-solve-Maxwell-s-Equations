clear; clc; close all;

%%  Choose datasets to compare 
% A is the target grid (B will be interpolated to A)
fnA = 'PINNs_3D.mat'; 
labelA = 'PINNs';
fnB = 'FDTD_3D.mat'; 
labelB = 'FDTD';

assert(isfile(fnA) && isfile(fnB), 'Input .mat files not found.');

%%  Load data 
SA = load(fnA); 
SB = load(fnB);
A = pick_struct(SA); 
B = pick_struct(SB);

xa=A.x(:); 
ya=A.y(:); 
za=A.z(:); 
ta=A.t(:);
xb=B.x(:); 
yb=B.y(:); 
zb=B.z(:); 
tb=B.t(:);

fprintf('%s grid (nodes) = [%d %d %d], Nt=%d\n', labelA, numel(xa),numel(ya),numel(za),numel(ta));
fprintf('%s grid (nodes) = [%d %d %d], Nt=%d\n', labelB, numel(xb),numel(yb),numel(zb),numel(tb));

maybe = {'Ex','Ey','Ez','Hx','Hy','Hz'};
components = maybe( cellfun(@(c) isfield(A,c) && isfield(B,c), maybe) );
assert(~isempty(components), 'No common field components.'); 
nC = numel(components);

%%  Time pairing (A <- B) 
% Pair each A frame with the nearest B frame under a small tolerance.
dta = median(diff(ta)); 
dtb = median(diff(tb));
tol = max([dta, dtb, 1e-12]);
ia = (1:numel(ta))'; 
ib = zeros(size(ia));
for k=1:numel(ta), [~,j]=min(abs(tb-ta(k))); ib(k)=j; end
pair_ok = abs(tb(ib) - ta) <= tol;
ia = ia(pair_ok); 
ib = ib(pair_ok);
Nt = numel(ia);
fprintf('Paired %d time frames (tol = %.2e s)\n', Nt, tol);

%%  Metric buffers 
rmse = nan(Nt,nC);  
nrmse = nan(Nt,nC);  
l2rel = nan(Nt,nC);
rmse_g = nan(Nt,nC);  
nrmse_g = nan(Nt,nC);  
l2rel_g = nan(Nt,nC);
cosine = nan(Nt,nC);
rmsA = nan(Nt,nC);  
rmsB = nan(Nt,nC);  
amp_ratio = nan(Nt,nC);
alpha_fr = nan(Nt,nC);

% Accumulators for global gain (alpha*)
acc_vu = zeros(1,nC);  % sum <V, U>
acc_vv = zeros(1,nC);  % sum <V, V>
tiny = 1e-300;

%%  Main evaluation loop 
for k=1:Nt
    kA = ia(k); 
    kB = ib(k);

    for ic=1:nC
        c = components{ic};

        % Infer staggered axes (nodes vs. cell centers) by size
        [xA,yA,zA] = axes_for_component(A, c, xa, ya, za);
        [xB,yB,zB] = axes_for_component(B, c, xb, yb, zb);

        % Pull frames on native grids
        U3 = double(A.(c)(1:numel(xA),1:numel(yA),1:numel(zA),kA));
        V3_src = double(B.(c)(1:numel(xB),1:numel(yB),1:numel(zB),kB));

        % Interpolate B -> A (3D, linear; no extrapolation)
        G = griddedInterpolant({xB,yB,zB}, V3_src, 'linear','none');
        V3 = G({xA,yA,zA}); 
        V3(~isfinite(V3)) = 0;

        % Vectorize
        U = U3(:);
        V = V3(:);
        bad = ~isfinite(U) | ~isfinite(V);
        if any(bad), U(bad)=0; V(bad)=0; end

        % RMS per frame
        rA = sqrt(mean(U.^2)); 
        rB = sqrt(mean(V.^2));
        rmsA(k,ic) = max(rA, tiny); 
        rmsB(k,ic) = max(rB, tiny);
        amp_ratio(k,ic) = rmsA(k,ic) / rmsB(k,ic);

        % Cosine similarity (shape only)
        dotUV = sum(U.*V); 
        nU = norm(U,2); 
        nV = norm(V,2);
        cosine(k,ic) = dotUV / max(nU*nV, tiny);

        % Per-frame optimal gain and gain-adjusted errors
        alpha = dotUV / max(sum(V.^2), tiny);
        alpha_fr(k,ic) = alpha;
        Vhat = alpha * V;

        Dg = U - Vhat;
        rmse_g(k,ic)  = sqrt(mean(Dg.^2));
        nrmse_g(k,ic) = rmse_g(k,ic) / max(sqrt(mean(Vhat.^2)), tiny);
        l2rel_g(k,ic) = norm(Dg,2) / max(norm(Vhat,2), tiny);

        % Plain errors (no gain)
        D = U - V;
        rmse(k,ic) = sqrt(mean(D.^2));
        nrmse(k,ic) = rmse(k,ic) / rmsB(k,ic);
        l2rel(k,ic) = norm(D,2) / max(norm(V,2), tiny);

        % Accumulate for global alpha*
        acc_vu(ic) = acc_vu(ic) + dotUV;
        acc_vv(ic) = acc_vv(ic) + sum(V.^2);
    end
end

%%  Near-zero reference frames 
% Mark frames where all reference components are essentially zero.
rB_peak = max(rmsB,[],1);
ratio = rmsB ./ max(rB_peak, tiny);
idx_out = all(ratio < 1e-6, 2);
if any(idx_out)
    fprintf('Detected %d near-zero reference frames: kept in curves, excluded in summary.\n', nnz(idx_out));
else
    fprintf('No near-zero reference frames detected.\n');
end
use = ~idx_out;

%%  Global alpha* (per component) 
alpha_glob = acc_vu ./ max(acc_vv, tiny);
fprintf('\n== Global gain (alpha*) per component (B->A) ==\n');
for ic=1:nC
    fprintf('  %-2s: alpha* = %.4e\n', components{ic}, alpha_glob(ic)); 
end

%%  Summary over valid frames 
Summary = struct();
for ic=1:nC
    c = components{ic};
    Summary.(c).NRMSE_mean = mean(nrmse(use,ic));
    Summary.(c).L2rel_mean = mean(l2rel(use,ic));
    Summary.(c).cosine_mean = mean(cosine(use,ic));
    Summary.(c).gNRMSE_mean = mean(nrmse_g(use,ic));
    Summary.(c).gL2rel_mean = mean(l2rel_g(use,ic));
    Summary.(c).kappa_median = median(amp_ratio(use,ic));
    Summary.(c).alpha_global = alpha_glob(ic);
end

fprintf('\n== Summary (%s vs %s) over %d/%d frames ==\n', labelA, labelB, nnz(use), Nt);
for ic=1:nC
    c = components{ic};
    fprintf(['  %-2s: NRMSE=%.3e | L2rel=%.3e || ' ...
             'cos=%.4f | gNRMSE=%.3e | gL2rel=%.3e || ' ...
             'kappa_med=%.3e | alpha*=%.3e\n'], ...
        c, Summary.(c).NRMSE_mean, Summary.(c).L2rel_mean, ...
           Summary.(c).cosine_mean, Summary.(c).gNRMSE_mean, Summary.(c).gL2rel_mean, ...
           Summary.(c).kappa_median, Summary.(c).alpha_global);
end

%%  Save CSV (time series) 
T = table(ta(pair_ok), ia, ib, idx_out, 'VariableNames',{'t','idxA','idxB','is_outlier'});
for ic=1:nC
    nm = components{ic};
    T.(['RMSA_' nm]) = rmsA(:,ic);
    T.(['RMSB_' nm]) = rmsB(:,ic);
    T.(['RMSE_' nm]) = rmse(:,ic);
    T.(['NRMSE_' nm]) = nrmse(:,ic);
    T.(['L2rel_' nm]) = l2rel(:,ic);
    T.(['cos_' nm]) = cosine(:,ic);
    T.(['alpha_' nm]) = alpha_fr(:,ic);
    T.(['RMSEg_' nm]) = rmse_g(:,ic);
    T.(['NRMSEg_' nm]) = nrmse_g(:,ic);
    T.(['L2relg_' nm]) = l2rel_g(:,ic);
    T.(['kappa_' nm]) = amp_ratio(:,ic);
end
writetable(T,'metrics_time_series.csv');

%%  Save CSV (summary) 
S = cell(nC,8);
for ic=1:nC
    c = components{ic};
    S{ic,1} = c;
    S{ic,2} = Summary.(c).NRMSE_mean;
    S{ic,3} = Summary.(c).L2rel_mean;
    S{ic,4} = Summary.(c).cosine_mean;
    S{ic,5} = Summary.(c).gNRMSE_mean;
    S{ic,6} = Summary.(c).gL2rel_mean;
    S{ic,7} = Summary.(c).kappa_median;
    S{ic,8} = Summary.(c).alpha_global;
end
TS = cell2table(S, 'VariableNames',{'component','NRMSE_mean','L2rel_mean','cosine_mean','gNRMSE_mean','gL2rel_mean','kappa_med','alpha_global'});
writetable(TS,'metrics_summary.csv');

%%  Plots 
% RMS diagnostics (A vs. B) on log scale
fig = figure('Color','w','Position',[100 100 1100 480]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
co = lines(nC);

nexttile; 
hold on; 
grid on; 
set(gca,'YScale','log');
for ic=1:nC, semilogy(ta(pair_ok)*1e9, rmsB(:,ic),'LineWidth',1.2,'Color',co(ic,:)); end
if any(idx_out)
    yl = ylim; 
    ybase = max(1e-30, yl(1)*1.2);
    plot(ta(pair_ok & idx_out)*1e9, ybase*ones(nnz(idx_out),1),'r.','MarkerSize',12);
end
xlabel('t (ns)'); 
ylabel('RMS'); 
title(sprintf('%s RMS (ref, interpolated)', labelB));
legend(components,'Location','best');

nexttile; 
hold on; 
grid on; 
set(gca,'YScale','log');
for ic=1:nC, semilogy(ta(pair_ok)*1e9, rmsA(:,ic),'LineWidth',1.2,'Color',co(ic,:)); end
if any(idx_out)
    yl = ylim; 
    ybase = max(1e-30, yl(1)*1.2);
    plot(ta(pair_ok & idx_out)*1e9, ybase*ones(nnz(idx_out),1),'r.','MarkerSize',12);
end
xlabel('t (ns)'); 
ylabel('RMS'); 
title(sprintf('%s RMS (target)', labelA));
legend(components,'Location','best');

saveas(fig,'rms_AB_diag.png'); 
close(fig);

% Error time series (log y)
plot_metric_time('RMSE comparison', rmse, ta(pair_ok), components, idx_out, 'RMSE','rmse_time_all.png');
plot_metric_time('NRMSE comparison', nrmse, ta(pair_ok), components, idx_out, 'NRMSE','nrmse_time_all.png');
plot_metric_time('L2rel comparison', l2rel, ta(pair_ok), components, idx_out, 'L2rel','l2rel_time_all.png');

% Structure metrics (linear y for cosine; linear for gain-adjusted errors)
plot_metric_time_linear('Cosine similarity', cosine,  ta(pair_ok), components, idx_out, 'cos', 'cosine_time_all.png');
plot_metric_time_linear('gNRMSE (gain-adjusted)', nrmse_g, ta(pair_ok), components, idx_out, 'gNRMSE', 'nrmse_gain_time_all.png');
plot_metric_time_linear('gL2rel (gain-adjusted)', l2rel_g, ta(pair_ok), components, idx_out, 'gL2rel', 'l2rel_gain_time_all.png');

% Amplitude ratio (log y)
plot_metric_time('Amplitude ratio (A / B->A)', amp_ratio, ta(pair_ok), components, idx_out, 'ratio','amp_ratio_time_all.png');

% Per-component RMSE plots
for ic=1:nC
    plot_metric_time([components{ic} ' - RMSE over time'], rmse(:,ic), ta(pair_ok), {components{ic}}, idx_out, 'RMSE', ['rmse_time_' components{ic} '.png']);
end

% Mid-Z slices at three times (always interpolate B->A first)
kk_show = unique(round(linspace(1,Nt,3)));
for kk = kk_show
    kA=ia(kk); 
    kB=ib(kk);
    for ic=1:nC
        c = components{ic};
        [xA,yA,zA] = axes_for_component(A, c, xa, ya, za);
        [xB,yB,zB] = axes_for_component(B, c, xb, yb, zb);
        midZ = round(numel(zA)/2);

        UA = squeeze(double(A.(c)(1:numel(xA),1:numel(yA),midZ,kA)));

        V3_src = double(B.(c)(1:numel(xB),1:numel(yB),1:numel(zB),kB));
        G3D = griddedInterpolant({xB,yB,zB}, V3_src, 'linear','none');
        V3A = G3D({xA,yA,zA}); 
        V3A(~isfinite(V3A))=0;
        VA = squeeze(V3A(:,:,midZ));

        Vdiff = abs(UA - VA);
        clim = nice_clim(cat(3,UA,VA));

        fig = figure('Color','w','Position',[100 100 1280 400]);
        tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
        t_ns = ta(kA)*1e9;
        nexttile; 
        imagesc(xA,yA,UA'); 
        axis xy tight; 
        colorbar; 
        caxis(clim); 
        title([labelA ' (' c ')']); 
        xlabel('x (m)'); 
        ylabel('y (m)');
        nexttile; 
        imagesc(xA,yA,VA'); 
        axis xy tight; 
        colorbar; 
        caxis(clim); 
        title([labelB ' -> ' labelA]); 
        xlabel('x (m)'); 
        ylabel('y (m)');
        nexttile; 
        imagesc(xA,yA,Vdiff'); 
        axis xy tight; 
        colorbar; 
        title('|Diff|'); 
        xlabel('x (m)'); 
        ylabel('y (m)');
        sgtitle(sprintf('%s slice, t=%.2f ns (z-index %d)', c, t_ns, midZ));
        saveas(fig, sprintf('slice_%s_t%03d.png', c, kk)); 
        close(fig);
    end
end

disp('Done. Wrote metrics_time_series.csv / metrics_summary.csv and multiple PNG files.');

%%  functions 
function S = pick_struct(SS)
    % Accept EM, EMData, or root struct as the container.
    if isfield(SS,'EM'), S=SS.EM;
    elseif isfield(SS,'EMData'), S=SS.EMData;
    else, S=SS;
    end
end

function [xx,yy,zz] = axes_for_component(S, comp, xnodes, ynodes, znodes)
    % Return correct axes for a staggered component based on its size.
    sz = size(S.(comp)); 
    if numel(sz)<4, sz(4)=1; end
    xx = pick_axis(xnodes, sz(1));
    yy = pick_axis(ynodes, sz(2));
    zz = pick_axis(znodes, sz(3));
end

function ax = pick_axis(nodes, n)
    % Choose node locations or cell centers to match dimension n.
    if n == numel(nodes)          % on nodes
        ax = nodes;
    elseif n == numel(nodes)-1    % on cell centers
        ax = 0.5*(nodes(1:end-1)+nodes(2:end));
    else
        error('Dimension mismatch: n=%d, nodes=%d. Cannot infer axis.', n, numel(nodes));
    end
end

function plot_metric_time(title_str, metric, t, components, idx_out, ylab, fname)
    % Plot time series on log scale, hide near-zero reference frames.
    t=t(:);
    if isvector(metric), metric=metric(:); end
    nC = size(metric,2);
    fig=figure('Color','w'); 
    hold on; 
    grid on; 
    set(gca,'YScale','log');
    co=lines(nC);
    for ic=1:nC
        v=metric(:,ic); 
        v(idx_out)=NaN;
        semilogy(t*1e9, v, 'LineWidth',1.2,'Color',co(ic,:));
    end
    if any(idx_out)
        yl=ylim; 
        yb=max(1e-30,yl(1)*1.2);
        plot(t(idx_out)*1e9, yb*ones(nnz(idx_out),1), 'r.', 'MarkerSize',12);
    end
    xlabel('t (ns)'); 
    ylabel(ylab); 
    title(title_str);
    if nC>1, legend(components,'Location','best'); end
    saveas(fig,fname); 
    close(fig);
end

function plot_metric_time_linear(title_str, metric, t, components, idx_out, ylab, fname)
    % Plot time series on linear scale, hide near-zero reference frames.
    t=t(:);
    if isvector(metric), metric=metric(:); end
    nC=size(metric,2);
    fig=figure('Color','w'); 
    hold on; 
    grid on;
    co=lines(nC);
    for ic=1:nC
        v=metric(:,ic); v(idx_out)=NaN;
        plot(t*1e9, v, 'LineWidth',1.2,'Color',co(ic,:));
    end
    if any(idx_out)
        yl=ylim; yb=yl(1)+0.02*(yl(2)-yl(1));
        plot(t(idx_out)*1e9, yb*ones(nnz(idx_out),1), 'r.', 'MarkerSize',12);
    end
    xlabel('t (ns)'); 
    ylabel(ylab); 
    title(title_str);
    if nC>1, legend(components,'Location','best'); end
    saveas(fig,fname); 
    close(fig);
end

function cl = nice_clim(A)
    % Choose a color scale that spans the data range, with a safe fallback.
    v=A(:); 
    v=v(isfinite(v));
    if isempty(v), cl=[-1 1]; return; end
    mn=min(v); 
    mx=max(v);
    if mn==mx
        s=max(1e-12,abs(mx)); 
        cl=mx+s*[-1 1]; 
    else
        cl=[mn mx]; 
    end
end