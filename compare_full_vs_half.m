clear; clc; close all;

%%  Inputs 
% Two PINNs runs to compare (A is the reference grid, B is mapped to A)
fn_full = 'PINNs_3D_full.mat';
fn_half = 'PINNs_3D_half.mat';

% Tag used in output filenames and folders
TAG = 'data_eff_full_vs_half';

% Threshold to mark near-zero reference frames (relative to peak RMS)
NEAR_ZERO_RATIO = 1e-6;

%%  Load 
Afull = load_any(fn_full);   % struct with fields Ex..Hz, x,y,z,t
Bhalf = load_any(fn_half);

% Common components present in both datasets
maybe = {'Ex','Ey','Ez','Hx','Hy','Hz'};
components = maybe( cellfun(@(c) isfield(Afull,c) && isfield(Bhalf,c), maybe) );
assert(~isempty(components), 'No common Ex/Ey/Ez/Hx/Hy/Hz components found.');

%%  Run both directions 
compare_pair(Afull, Bhalf, components, [TAG '_Aref_full'], NEAR_ZERO_RATIO);  % A = full as ref
compare_pair(Bhalf, Afull, components, [TAG '_Aref_half'], NEAR_ZERO_RATIO);  % A = half as ref

disp('Done. Bidirectional comparison complete.');

%%  functions
function S = load_any(fn)
    assert(isfile(fn), 'File not found: %s', fn);
    L = load(fn);
    if isfield(L,'EM'), S = L.EM;
    elseif isfield(L,'EMData'), S = L.EMData;
    else, S = L;
    end
    req = {'x','y','z','t'};
    assert(all(isfield(S,req)), 'File %s is missing coordinate fields x/y/z/t', fn);
end

function compare_pair(Aref, Btar, components, tag, near_zero_ratio)
    % Compare Btar mapped to Aref (Aref is the denominator and grid)
    tiny = 1e-300;

    % Coordinates and time
    xa=Aref.x(:); 
    ya=Aref.y(:); 
    za=Aref.z(:); 
    ta=Aref.t(:);
    xb=Btar.x(:); 
    yb=Btar.y(:); 
    zb=Btar.z(:); 
    tb=Btar.t(:);

    fprintf('\n=== %s ===\n', tag);
    fprintf('Ref  grid (nodes) = [%d %d %d], Nt=%d\n', numel(xa),numel(ya),numel(za),numel(ta));
    fprintf('Tgt  grid (nodes) = [%d %d %d], Nt=%d\n', numel(xb),numel(yb),numel(zb),numel(tb));

    %  Time pairing (A <- B) 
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
    nC = numel(components);
    fprintf('Paired %d time frames (tol = %.2e s)\n', Nt, tol);

    %  Buffers for metrics 
    rmse = nan(Nt,nC);
    nrmse = nan(Nt,nC);
    l2rel = nan(Nt,nC);
    cosine = nan(Nt,nC);
    g_nrmse = nan(Nt,nC);
    g_l2rel = nan(Nt,nC);
    alpha_t = nan(Nt,nC);        % per-frame alpha
    kappa_t = nan(Nt,nC);        % per-frame median amplitude ratio
    rmsRef = nan(Nt,nC);        % reference RMS
    rmsTgt = nan(Nt,nC);        % target RMS (after mapping)

    %  Main loop over paired frames 
    for k = 1:Nt
        kA = ia(k); 
        kB = ib(k);
        for ic = 1:nC
            c = components{ic};

            % Stagger-aware axes (nodes vs. cell centers)
            [xA_c,yA_c,zA_c] = axes_for_component(Aref, c, xa, ya, za);
            [xB_c,yB_c,zB_c] = axes_for_component(Btar, c, xb, yb, zb);

            % Pull frames
            UA3 = double( Aref.(c)(1:numel(xA_c), 1:numel(yA_c), 1:numel(zA_c), kA) );  % reference on its grid
            UB3 = double( Btar.(c)(1:numel(xB_c), 1:numel(yB_c), 1:numel(zB_c), kB) );  % target on its grid

            % Map target -> reference grid (3D linear; no extrapolation)
            G = griddedInterpolant({xB_c, yB_c, zB_c}, UB3, 'linear', 'none');
            UBm3 = G({xA_c, yA_c, zA_c});
            UBm3(~isfinite(UBm3)) = 0;  % outside convex hull -> set to 0 (PEC-safe)

            % Vectorize fields
            UR = UA3(:);   % reference vector
            UT = UBm3(:);  % target-mapped vector
            bad = ~isfinite(UR) | ~isfinite(UT);
            if any(bad), UR(bad)=0; UT(bad)=0; end

            % Errors
            D = UT - UR;

            % RMS per frame
            rA = sqrt(mean(UR.^2));
            rT = sqrt(mean(UT.^2));
            rmsRef(k,ic) = max(rA,tiny);
            rmsTgt(k,ic) = rT;

            % Plain metrics
            rmse(k,ic) = sqrt(mean(D.^2));
            nrmse(k,ic) = rmse(k,ic) / rmsRef(k,ic);
            l2rel(k,ic) = norm(D,2) / max(norm(UR,2), tiny);

            % Cosine similarity (shape)
            cosine(k,ic)= (UR.'*UT) / (norm(UR)*norm(UT) + tiny);

            % Per-frame optimal gain alpha: minimize || UR - alpha*UT ||^2
            num = (UT.'*UR);
            den = (UT.'*UT) + tiny;
            a_k = num / den;
            alpha_t(k,ic) = a_k;

            % Gain-adjusted errors
            E_gain = UR - a_k*UT;
            g_nrmse(k,ic) = sqrt(mean(E_gain.^2)) / rmsRef(k,ic);
            g_l2rel(k,ic) = norm(E_gain,2) / max(norm(UR,2), tiny);

            % Per-frame amplitude ratio (median)
            kappa_t(k,ic) = median( abs(UT) ./ max(abs(UR), tiny) );
        end
    end

    %  Near-zero reference frames (all components near zero) 
    rRef_peak = max(rmsRef,[],1);
    ratioRef = rmsRef ./ max(rRef_peak, tiny);
    idx_out = all(ratioRef < near_zero_ratio, 2);
    if any(idx_out)
        fprintf('Detected %d near-zero reference frames -> kept in curves, excluded in summary.\n', nnz(idx_out));
    else
        fprintf('No near-zero reference frames detected.\n');
    end
    idx_use = ~idx_out;

    %  Global alpha (B->A) per component over used frames 
    alpha_global = nan(1,nC);
    for ic=1:nC
        NUM=0; DEN=tiny;
        for k=find(idx_use).'
            [xA_c,yA_c,zA_c] = axes_for_component(Aref, components{ic}, xa, ya, za);
            [xB_c,yB_c,zB_c] = axes_for_component(Btar, components{ic}, xb, yb, zb);
            UA3 = double( Aref.(components{ic})(1:numel(xA_c),1:numel(yA_c),1:numel(zA_c), ia(k)) );
            UB3 = double( Btar.(components{ic})(1:numel(xB_c),1:numel(yB_c),1:numel(zB_c), ib(k)) );
            G = griddedInterpolant({xB_c,yB_c,zB_c}, UB3, 'linear','none');
            UBm3 = G({xA_c,yA_c,zA_c}); 
            UBm3(~isfinite(UBm3))=0;
            UR = UA3(:); 
            UT = UBm3(:); 
            bad=~isfinite(UR)|~isfinite(UT); 
            if any(bad), UR(bad)=0; UT(bad)=0; end
            NUM = NUM + (UT.'*UR);
            DEN = DEN + (UT.'*UT);
        end
        alpha_global(ic) = NUM / DEN;
    end

    %  Summary over used frames 
    Summary = struct();
    for ic=1:nC
        cm = components{ic};
        Summary.(cm).NRMSE_mean = mean(nrmse(idx_use,ic));
        Summary.(cm).L2rel_mean = mean(l2rel(idx_use,ic));
        Summary.(cm).gNRMSE_mean = mean(g_nrmse(idx_use,ic));
        Summary.(cm).gL2rel_mean = mean(g_l2rel(idx_use,ic));
        Summary.(cm).cos_mean = mean(cosine(idx_use,ic));
        Summary.(cm).kappa_med = median(kappa_t(idx_use,ic));
        Summary.(cm).alpha_global = alpha_global(ic);
    end

    %  Print compact summary 
    fprintf('\n== Global gain (alpha*) per component (B->A) ==\n');
    for ic=1:nC
        fprintf('  %-2s: alpha* = %.4e\n', components{ic}, alpha_global(ic));
    end
    fprintf('\n== Summary (%s) over %d/%d frames ==\n', tag, nnz(idx_use), Nt);
    for ic=1:nC
        c=components{ic};
        fprintf('  %-2s: NRMSE=%9.3e | L2rel=%9.3e || cos=% .4f | gNRMSE=%9.3e | gL2rel=%9.3e || kappa_med=%9.3e | alpha*=% .3e\n', ...
            c, Summary.(c).NRMSE_mean, Summary.(c).L2rel_mean, Summary.(c).cos_mean, ...
               Summary.(c).gNRMSE_mean, Summary.(c).gL2rel_mean, ...
               Summary.(c).kappa_med,   Summary.(c).alpha_global);
    end

    %  Write CSV: time series 
    T = table( ta(pair_ok), ia, ib, idx_out, 'VariableNames',{'t','idxA','idxB','is_nearzero'} );
    for ic=1:nC
        nm = components{ic};
        T.(['RMSE_' nm]) = rmse(:,ic);
        T.(['NRMSE_' nm]) = nrmse(:,ic);
        T.(['L2rel_' nm]) = l2rel(:,ic);
        T.(['cosine_' nm]) = cosine(:,ic);
        T.(['gNRMSE_' nm]) = g_nrmse(:,ic);
        T.(['gL2rel_' nm]) = g_l2rel(:,ic);
        T.(['alpha_frame_' nm]) = alpha_t(:,ic);
        T.(['kappa_' nm]) = kappa_t(:,ic);
        T.(['rmsRef_' nm]) = rmsRef(:,ic);
        T.(['rmsTgt_' nm]) = rmsTgt(:,ic);
    end
    writetable(T, ['metrics_time_series_' tag '.csv']);

    %  Write CSV: summary 
    Srows = cell(nC,8);
    for ic=1:nC
        c=components{ic};
        Srows{ic,1}=c;
        Srows{ic,2}=Summary.(c).NRMSE_mean;
        Srows{ic,3}=Summary.(c).L2rel_mean;
        Srows{ic,4}=Summary.(c).cos_mean;
        Srows{ic,5}=Summary.(c).gNRMSE_mean;
        Srows{ic,6}=Summary.(c).gL2rel_mean;
        Srows{ic,7}=Summary.(c).kappa_med;
        Srows{ic,8}=Summary.(c).alpha_global;
    end
    TS = cell2table(Srows,'VariableNames',{'component','NRMSE_mean','L2rel_mean','cos_mean', ...
                                           'gNRMSE_mean','gL2rel_mean','kappa_med','alpha_global'});
    writetable(TS,['metrics_summary_' tag '.csv']);

    %  Plots 
    outdir = tag; if ~exist(outdir,'dir'), mkdir(outdir); end

    % RMS of A (ref) and mapped B (tgt)
    fig = figure('Color','w'); 
    hold on; 
    grid on; 
    set(gca,'YScale','log');
    co = lines(nC);
    for ic=1:nC, semilogy(ta(pair_ok)*1e9, rmsRef(:,ic),'LineWidth',1.2,'Color',co(ic,:)); end
    for ic=1:nC, semilogy(ta(pair_ok)*1e9, rmsTgt(:,ic),'--','LineWidth',1.1,'Color',co(ic,:)); end
    if any(idx_out), yl=ylim; yb=max(1e-30,yl(1)*1.2); plot(ta(pair_ok & idx_out)*1e9,yb*ones(nnz(idx_out),1),'r.','MarkerSize',14); end
    xlabel('t (ns)'); 
    ylabel('RMS'); 
    title(sprintf('RMS over time - %s\nsolid=Ref(A)  dashed=Tgt(B)', tag));
    legend([strcat(components,' (A)'), strcat(components,' (B)'), {'near-zero'}],'Location','bestoutside');
    saveas(fig, fullfile(outdir,'rms_AB_diag.png')); 
    close(fig);

    % Time-series metrics
    plot_metric_time(outdir,'RMSE comparison',           rmse,     ta(pair_ok), components, idx_out, 'RMSE','rmse_time_all.png');
    plot_metric_time(outdir,'NRMSE comparison',          nrmse,    ta(pair_ok), components, idx_out, 'NRMSE','nrmse_time_all.png');
    plot_metric_time(outdir,'L2rel comparison',          l2rel,    ta(pair_ok), components, idx_out, 'L2rel','l2rel_time_all.png');
    plot_metric_time(outdir,'Cosine similarity',         cosine,   ta(pair_ok), components, idx_out, 'cosine','cosine_time_all.png');
    plot_metric_time(outdir,'gNRMSE (gain-adjusted)',    g_nrmse,  ta(pair_ok), components, idx_out, 'gNRMSE','nrmse_gain_time_all.png');
    plot_metric_time(outdir,'gL2rel (gain-adjusted)',    g_l2rel,  ta(pair_ok), components, idx_out, 'gL2rel','l2rel_gain_time_all.png');
    plot_metric_time(outdir,'Amplitude ratio (median kappa)', kappa_t, ta(pair_ok), components, idx_out, 'kappa (median)','amp_ratio_time_all.png');

    % Per-component RMSE
    for ic=1:nC
        plot_metric_time(outdir,[components{ic} ' - RMSE over time'], rmse(:,ic), ta(pair_ok), {components{ic}}, idx_out, 'RMSE', ['rmse_time_' components{ic} '.png']);
    end

    fprintf('Saved plots to folder: %s\n', outdir);
end

function [xx,yy,zz] = axes_for_component(S, comp, xnodes, ynodes, znodes)
    % Select correct axes for a staggered component by matching dimensions.
    sz = size(S.(comp)); 
    if numel(sz)<4, sz(4)=1; end
    xx = pick_axis(xnodes, sz(1));
    yy = pick_axis(ynodes, sz(2));
    zz = pick_axis(znodes, sz(3));
end

function ax = pick_axis(nodes, n)
    % Use nodes or cell centers to match length n.
    if n == numel(nodes)          % on nodes
        ax = nodes;
    elseif n == numel(nodes)-1    % on cell centers
        ax = 0.5*(nodes(1:end-1)+nodes(2:end));
    else
        error('Dimension mismatch: n=%d, nodes=%d. Cannot infer axis.', n, numel(nodes));
    end
end

function plot_metric_time(outdir, title_str, metric, t, components, idx_out, ylab, fname)
    % Plot metric time series; log y except for cosine.
    t = t(:);
    if isvector(metric), metric = metric(:); end
    nC = size(metric,2);
    fig = figure('Color','w'); 
    hold on; 
    grid on;
    if ~contains(lower(ylab),'cos'), set(gca,'YScale','log'); end
    co = lines(nC);
    for ic=1:nC
        v = metric(:,ic); v(idx_out)=NaN;
        plot(t*1e9, v, 'LineWidth',1.2, 'Color', co(ic,:));
    end
    if any(idx_out)
        yl = ylim; 
        yb = max(1e-30, yl(1)*1.2);
        plot(t(idx_out)*1e9, yb*ones(nnz(idx_out),1), 'r.', 'MarkerSize',14);
    end
    xlabel('t (ns)'); 
    ylabel(ylab); 
    title(title_str);
    if numel(components)>1, legend([components, {'near-zero'}],'Location','bestoutside'); end
    saveas(fig, fullfile(outdir, fname)); 
    close(fig);
end