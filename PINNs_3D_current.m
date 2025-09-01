clear; clc; close all;
rng(2025,'twister');

%% Geometry / grid / constants 
Lx=0.5; 
Ly=0.25; 
Lz=0.25;
Nx=50; 
Ny=25; 
Nz=25;
x = linspace(0,Lx,Nx+1)'; 
y = linspace(0,Ly,Ny+1)'; 
z = linspace(0,Lz,Nz+1)';
dx=Lx/Nx; 
dy=Ly/Ny; 
dz=Lz/Nz;

c0=3e8; 
mu0=4*pi*1e-7; 
eps0=1/(mu0*c0^2); 
eta0=sqrt(mu0/eps0);

% time grid for inference
cfl=0.99;
dt = cfl/(c0*sqrt(1/dx^2+1/dy^2+1/dz^2));
T_max=2e-9;
t_all=(0:ceil(T_max/dt))'*dt; 
N_frame=numel(t_all);

% time gates
T_gate = 0.35*T_max;  % Ez correction uses smoothstep
T_anchor = 0.10*T_gate; % early anchors active window

%%  Initial Ez (Gaussian), H=0
sigma = 6*dx;
Sx = @(X) (X.*(Lx-X))/((Lx/2)^2);
Sy = @(Y) (Y.*(Ly-Y))/((Ly/2)^2);
Ez0fun = @(X,Y,Z) ( Sx(X).*Sy(Y) ) .* ...
                   exp(-((X-Lx/2).^2+(Y-Ly/2).^2+(Z-Lz/2).^2)/(2*sigma^2));

N_init=12000; 
margin=2*dx;
runi=@(a,b,n)a+(b-a).*rand(n,1);
X0=[runi(margin,Lx-margin,N_init), ...
    runi(margin,Ly-margin,N_init), ...
    runi(margin,Lz-margin,N_init), ...
    zeros(N_init,1) ];

E_init=zeros(N_init,3);
E_init(:,3)=Ez0fun(X0(:,1),X0(:,2),X0(:,3));   % wrapped Ez0
H_init=zeros(N_init,3);
Y0=[E_init,H_init];   % [Ex Ey Ez Hx Hy Hz]

%%  Collocation sampling 
N_phys_total=120000; 
bl_ratio=0.2; 
bl_th=2*dx;
sample_phys = @(N,Tspan) sample_phys_points_v5(N, bl_ratio, bl_th, Lx,Ly,Lz, Tspan);

%%  Normalization stats 
Xp_preview = sample_phys(N_phys_total, T_max);
Xfaces = sample_faces(1000, Lx,Ly,Lz, T_max);
X_for_norm = [X0; Xp_preview; Xfaces];
X_mean=mean(X_for_norm,1); 
X_std=std(X_for_norm,[],1)+1e-10;

%%  Network (tanh MLP, stable choose) 
layers = [
    featureInputLayer(4, 'Name', 'input')
    fullyConnectedLayer(128, 'Name', 'fc1')
    tanhLayer('Name', 'tanh1')
    fullyConnectedLayer(128, 'Name', 'fc2')
    tanhLayer('Name', 'tanh2')
    fullyConnectedLayer(128, 'Name', 'fc3')
    tanhLayer('Name', 'tanh3')
    fullyConnectedLayer(128, 'Name', 'fc4')
    tanhLayer('Name', 'tanh4')
    fullyConnectedLayer(128, 'Name', 'fc5')
    tanhLayer('Name', 'tanh5')
    fullyConnectedLayer(6, 'Name', 'output')
    ];

net=dlnetwork(layerGraph(layers));
%%  Schedules / hyperparameters 
EPOCHS = 12000;
B_IC = 4000;
B_PHYS = 10000;
% B_PHYS = 5000;  % Experiments of Data Efficiency

LR0 = 5e-5;       % base LR after warm-up
decay = 3000;       % halving period after warm-up
Ew = 800;        % warm-up epochs
LR_start = 1e-5;    % warm-up start

eps_interior = 4.5*min([dx,dy,dz]);  % margin from walls for PDE points

% weights: [lam_data, lam_phys, lam_div, lam_bc]
sched = @(e) deal( ...
    (e<=4000 )*8  + (e>4000 & e<=9000)*3  + (e>9000)*1, ...       % data
    (e<=4000 )*8  + (e>4000 & e<=9000)*14 + (e>9000)*22, ...      % PDE core
    (e<=4000 )*0  + (e>4000 & e<=9000)*5e-3 + (e>9000)*1e-2, ...  % divergence
    0 ...
);

% Faraday > Ampere early
alpha_faraday_sched = @(e) (e<=2000)*6.0 + (e>2000 & e<=7000)*3.0 + (e>7000)*1.5;

% t=0 derivative anchor
W_CURL0 = 5e-2;

% early value anchors (H strong, E light)
N_ANC_H = 3500;  
N_ANC_E = 1500;
anc_w_sched = @(e) deal( ...
    (e<=2000)*1.5 + (e>2000 & e<=6000)*(1.5*exp(-(e-2000)/2500)) + (e>6000)*0.1, ... % H
    (e<=2000)*0.03+ (e>2000 & e<=6000)*(0.03*exp(-(e-2000)/2000)) + (e>6000)*0.01 ...% E
);

%%  Live figures (during training) 
C = [0 114 189; 217 83 25; 237 177 32; 126 47 142; 119 172 48; 77 190 238; 162 20 47]/255;

% total (log)
figTotal = figure('Name','Total Loss, log'); 
axT = gca; axT.YScale='log'; grid on; hold on; set(gcf,'Color','w');
loss_line = animatedline('DisplayName','Total loss','LineWidth',1.8,'Color',C(1,:));

% raw components (log)
fig_raw = figure('Name','Loss (raw components, log)'); 
ax1 = gca; ax1.YScale='log'; grid on; hold on; set(gcf,'Color','w');
al_Ld = animatedline('DisplayName','$L_d$ (data)', 'LineWidth',1.6,'Color',C(1,:),'LineStyle','-');
al_LAmp = animatedline('DisplayName','$L_{Amp}$', 'LineWidth',1.6,'Color',C(2,:),'LineStyle','-');
al_LFar = animatedline('DisplayName','$L_{Far}$ (raw)', 'LineWidth',1.6,'Color',C(4,:),'LineStyle','--');
al_LdivE = animatedline('DisplayName','$\|\nabla\!\cdot E\|^2$', 'LineWidth',1.6,'Color',C(3,:),'LineStyle',':');
al_LdivH = animatedline('DisplayName','$\|\nabla\!\cdot \tilde{H}\|^2$','LineWidth',1.6,'Color',C(5,:),'LineStyle','-.');
legend('Location','northeast','Interpreter','latex','Box','off');

% weighted contributions (log)
fig_weighted = figure('Name','Loss (weighted contributions, log)');
ax2 = gca; ax2.YScale='log'; grid on; hold on; set(gcf,'Color','w');
al_Wdata = animatedline('DisplayName','$\lambda_{data}\,L_d$', 'LineWidth',1.8,'Color',C(1,:),'LineStyle','-');
al_WpdeTot = animatedline('DisplayName','$\lambda_{phys}\,L_{PDE}^{(total)}$', 'LineWidth',1.8,'Color',C(2,:),'LineStyle','-');
al_WpdeCore = animatedline('DisplayName','$\lambda_{phys}(L_{Amp}{+}\alpha L_{Far})$', 'LineWidth',1.4,'Color',C(4,:),'LineStyle','--');
al_Wdiv = animatedline('DisplayName','$\lambda_{div}\,L_{div}$', 'LineWidth',1.8,'Color',[0.3 0.3 0.3],'LineStyle','-.');
legend('Location','northeast','Interpreter','latex','Box','off');

%%  History buffers (for logs/plots) 
HIST = struct();
HIST.total = zeros(EPOCHS,1);
HIST.Ld = zeros(EPOCHS,1);
HIST.LPDE = zeros(EPOCHS,1);
HIST.LAmp = zeros(EPOCHS,1);
HIST.LFar = zeros(EPOCHS,1);
HIST.Ldiv = zeros(EPOCHS,1);
HIST.LdivE = zeros(EPOCHS,1);
HIST.LdivH = zeros(EPOCHS,1);

HIST.rmsAmp = zeros(EPOCHS,1);
HIST.rmsFar = zeros(EPOCHS,1);
HIST.rmsDiv = zeros(EPOCHS,1);
HIST.rmsHanc = zeros(EPOCHS,1);

HIST.lam_data = zeros(EPOCHS,1);
HIST.lam_phys = zeros(EPOCHS,1);
HIST.lam_div = zeros(EPOCHS,1);
HIST.alpha_fara = zeros(EPOCHS,1);

%%  Training loop 
trailingAvg=[]; 
trailingAvgSq=[];

for e=1:EPOCHS
    % LR: warm-up then step-decay
    if e <= Ew
        lr = LR_start + (LR0 - LR_start) * (e / Ew);
    else
        lr = LR0 * 0.5^( floor((e - Ew)/decay) );
    end

    % batches
    id = randperm(size(X0,1), min(B_IC,size(X0,1)));
    X0_mb=X0(id,:);  
    Y0_mb=Y0(id,:);
    Xp_mb=sample_phys(B_PHYS, T_max);

    X_mb=[X0_mb; Xp_mb];
    Y_mb=[Y0_mb; nan(size(Xp_mb,1),6)];
    Xn = (X_mb - X_mean)./X_std;
    X_dl = dlarray(Xn','CB'); Y_dl=dlarray(Y_mb','CB');
    physMask=false(1,size(X_mb,1)); physMask(size(X0_mb,1)+1:end)=true;

    % weights / anchors
    [lam_data, lam_phys, lam_div, lam_bc] = sched(e);
    alpha_faraday = alpha_faraday_sched(e);
    [W_Hanc, W_Eanc] = anc_w_sched(e);

    % loss and grads
    [loss,grads,Ld,Lp,Ldiv,stats] = dlfeval(@loss_Maxwell_PEC_splitgates_anchor, ...
        net, X_dl, Y_dl, physMask, ...
        X_mean, X_std, Lx,Ly,Lz, eps_interior, ...
        c0, eps0, eta0, alpha_faraday, ...
        lam_data, lam_phys, lam_div, lam_bc, ...
        sigma, T_max, T_gate, ...
        W_CURL0, N_ANC_H, N_ANC_E, T_anchor, W_Hanc, W_Eanc);

    % unpack stats
    s = double(gather(extractdata(stats)));
    LAmp = s(5); LFar = s(6);
    LdivE_raw = s(7); 
    LdivH_raw = s(8);

    % record
    HIST.total(e)=double(loss);   
    HIST.Ld(e)=double(Ld);
    HIST.LPDE(e)=double(Lp);      
    HIST.LAmp(e)=LAmp; 
    HIST.LFar(e)=LFar;
    HIST.Ldiv(e)=double(Ldiv);    
    HIST.LdivE(e)=LdivE_raw; 
    HIST.LdivH(e)=LdivH_raw;
    HIST.rmsAmp(e)=s(1); 
    HIST.rmsFar(e)=s(2); 
    HIST.rmsDiv(e)=s(3); 
    HIST.rmsHanc(e)=s(4);
    HIST.lam_data(e)=lam_data; 
    HIST.lam_phys(e)=lam_phys; 
    HIST.lam_div(e)=lam_div;
    HIST.alpha_fara(e)=alpha_faraday;

    % live lines
    addpoints(al_Ld,e,HIST.Ld(e)); 
    addpoints(al_LAmp,e,HIST.LAmp(e));
    addpoints(al_LFar,e,HIST.LFar(e)); 
    addpoints(al_LdivE,e,HIST.LdivE(e));
    addpoints(al_LdivH,e,HIST.LdivH(e));

    Wpde_total = HIST.lam_phys(e) * HIST.LPDE(e);
    Wpde_core = HIST.lam_phys(e) * ( HIST.LAmp(e) + HIST.alpha_fara(e)*HIST.LFar(e) );
    Wdiv = HIST.lam_div(e) * HIST.Ldiv(e);
    Wdat = HIST.lam_data(e) * HIST.Ld(e);
    addpoints(al_Wdata,e,Wdat); 
    addpoints(al_WpdeTot,e,Wpde_total);
    addpoints(al_WpdeCore,e,Wpde_core); 
    addpoints(al_Wdiv,e,Wdiv);

    addpoints(loss_line, e, double(gather(extractdata(loss))));
    drawnow limitrate;

    % clipping + Adam
    CLIP = 3;
    for i = 1:height(grads)
        g = grads.Value{i}; 
        gn = sqrt(sum(g.^2,'all'));
        if gn > CLIP
            grads.Value{i} = g * (CLIP/gn);
        end
    end
    [net,trailingAvg,trailingAvgSq] = adamupdate(net,grads,trailingAvg,trailingAvgSq,e,lr);

    % logs
    if mod(e,200)==0
        fprintf('lr=%.2e\n', lr);
    end
    if mod(e,400)==0
        fprintf('Epoch %5d | loss=%.3e | data=%.2e phys=%.2e div=%.2e | rmsAmp=%.2e rmsFar=%.2e rmsDiv=%.2e rmsHanc=%.2e\n', ...
            e, double(loss), double(Ld), double(Lp), double(Ldiv), s(1), s(2), s(3), s(4));
    end
end

%%  Export live figures (if open) 
try
    if exist('figTotal','var') && isvalid(figTotal)
        exportgraphics(figTotal, 'loss_total_live.png','Resolution',220);
        exportgraphics(figTotal, 'loss_total_live.pdf','ContentType','vector');
    end
    if exist('fig_raw','var') && isvalid(fig_raw)
        exportgraphics(fig_raw, 'loss_components_live.png','Resolution',220);
        exportgraphics(fig_raw, 'loss_components_live.pdf','ContentType','vector');
    end
    if exist('fig_weighted','var') && isvalid(fig_weighted)
        exportgraphics(fig_weighted, 'loss_weighted_live.png','Resolution',220);
        exportgraphics(fig_weighted, 'loss_weighted_live.pdf','ContentType','vector');
    end
catch ME
    warning('PINNs:ExportLiveFigures','Export live figures failed: %s. Fallback to saveas().', ME.message);
    if exist('figTotal','var') && isvalid(figTotal), saveas(figTotal, 'loss_total_live.png'); end
    if exist('fig_raw','var') && isvalid(fig_raw), saveas(fig_raw, 'loss_components_live.png'); end
    if exist('fig_weighted','var') && isvalid(fig_weighted), saveas(fig_weighted,'loss_weighted_live.png'); end
end

%%  Static plots (+ schedule marks) 
W = 75; 
MA = @(v,w) filter(ones(1,w)/w,1,v);          % moving average
marks_alpha = [2000, 7000];                            % Faraday steps
marks_sched = [4000, 9000];                            % weight steps
marks_lr = Ew + (0:floor((EPOCHS-Ew)/decay))*decay; % LR halvings
marks_all = unique([marks_alpha, marks_sched, marks_lr]);
mk = @(ax) arrayfun(@(m) xline(ax,m,'k:','HandleVisibility','off'), marks_all);

Wpde_total = HIST.lam_phys .* HIST.LPDE;
Wpde_core  = HIST.lam_phys .* ( HIST.LAmp + HIST.alpha_fara.*HIST.LFar );
Wdiv = HIST.lam_div  .* HIST.Ldiv;
Wdat = HIST.lam_data .* HIST.Ld;
Wtotal = Wdat + Wpde_total + Wdiv;

% raw
figR = figure('Name','Raw components (static)','Color','w'); 
axR = axes(figR); 
hold(axR,'on'); 
grid(axR,'on'); 
axR.YScale='log';
p1=plot(HIST.Ld,'Color',[0.00 0.45 0.74],'LineWidth',1.1);
p2=plot(HIST.LAmp,'Color',[0.85 0.33 0.10],'LineWidth',1.1);
p3=plot(HIST.LFar,'Color',[0.49 0.18 0.56],'LineStyle','--','LineWidth',1.1);
p4=plot(HIST.LdivE,'Color',[0.93 0.69 0.13],'LineStyle',':','LineWidth',1.1);
p5=plot(HIST.LdivH,'Color',[0.47 0.67 0.19],'LineStyle','-.','LineWidth',1.1);
plot(MA(HIST.Ld,W),':','Color',[0.00 0.45 0.74 0.6],'LineWidth',2.0);
plot(MA(HIST.LAmp,W), ':','Color',[0.85 0.33 0.10 0.6],'LineWidth',2.0);
plot(MA(HIST.LFar,W),'--','Color',[0.49 0.18 0.56 0.6],'LineWidth',2.0);
plot(MA(HIST.LdivE,W),':','Color',[0.93 0.69 0.13 0.6],'LineWidth',2.0);
plot(MA(HIST.LdivH,W),'-.' ,'Color',[0.47 0.67 0.19 0.6],'LineWidth',2.0);
mk(axR);
legend(axR,[p1 p2 p3 p4 p5], ...
  {'$L_d$','$L_{Amp}$','$L_{Far}$ (raw)','$\|\nabla\!\cdot E\|^2$','$\|\nabla\!\cdot \tilde{H}\|^2$'}, ...
  'Interpreter','latex','Location','northeast');
xlabel(axR,'Epoch'); 
ylabel(axR,'Unweighted value');
exportgraphics(figR,'loss_components_static.png','Resolution',220);
exportgraphics(figR,'loss_components_static.pdf','ContentType','vector');

% weighted
figW = figure('Name','Weighted contributions (static)','Color','w'); 
axW = axes(figW); 
hold(axW,'on'); 
grid(axW,'on'); 
axW.YScale='log';
q1=plot(Wdat,'LineWidth',1.2);
q2=plot(Wpde_total,'LineWidth',1.2);
q3=plot(Wdiv,'LineWidth',1.2,'LineStyle','-.','Color',[0.3 0.3 0.3]);
q4=plot(Wpde_core,'LineWidth',1.2,'LineStyle','--');
q5=plot(Wtotal,'LineWidth',1.6,'Color',[0.1 0.1 0.1]);
plot(MA(Wdat,W),':','LineWidth',2.0);
plot(MA(Wpde_total,W),':','LineWidth',2.0);
plot(MA(Wdiv,W),':','LineWidth',2.0,'Color',[0.3 0.3 0.3]);
plot(MA(Wpde_core,W),':','LineWidth',2.0);
plot(MA(Wtotal,W),':','LineWidth',2.0,'Color',[0.1 0.1 0.1]);
mk(axW);
legend(axW,[q1 q2 q3 q4 q5], ...
  {'$\lambda_{data}L_d$','$\lambda_{phys}L_{PDE}^{(total)}$', ...
   '$\lambda_{div}L_{div}$','$\lambda_{phys}(L_{Amp}{+}\alpha L_{Far})$', ...
   '$L_{\mathrm{total}}$'}, ...
  'Interpreter','latex','Location','northeast');
xlabel(axW,'Epoch'); 
ylabel(axW,'Weighted value');
exportgraphics(figW,'loss_weighted_static.png','Resolution',220);
exportgraphics(figW,'loss_weighted_static.pdf','ContentType','vector');

% total
figT = figure('Name','Total Loss (static)','Color','w'); 
axT2 = axes(figT); 
hold(axT2,'on'); 
grid(axT2,'on'); 
axT2.YScale='log';
plot(axT2, HIST.total,'b-','LineWidth',1.0);
plot(axT2, MA(HIST.total,W),'b:','LineWidth',2.0);
mk(axT2);
xlabel(axT2,'Epoch'); 
ylabel(axT2,'Total loss');
exportgraphics(figT,'loss_total_static.png','Resolution',220);
exportgraphics(figT,'loss_total_static.pdf','ContentType','vector');

% save history
vars = {'epoch','total','Ld','LPDE','LAmp','LFar','Ldiv','LdivE','LdivH', ...
        'rmsAmp','rmsFar','rmsDiv','rmsHanc', ...
        'lam_data','lam_phys','lam_div','alpha_fara', ...
        'W_data','W_PDE_total','W_div','W_PDE_core','W_total'};
T = table( (1:EPOCHS)', HIST.total, HIST.Ld, HIST.LPDE, HIST.LAmp, HIST.LFar, ...
           HIST.Ldiv, HIST.LdivE, HIST.LdivH, ...
           HIST.rmsAmp, HIST.rmsFar, HIST.rmsDiv, HIST.rmsHanc, ...
           HIST.lam_data, HIST.lam_phys, HIST.lam_div, HIST.alpha_fara, ...
           Wdat, Wpde_total, Wdiv, Wpde_core, Wtotal, ...
           'VariableNames', vars);
writetable(T,'history.csv');
save('HIST_final.mat','HIST','Wdat','Wpde_total','Wdiv','Wpde_core','Wtotal','-v7.3');

%%  Inference on grid (export) 
[Xg,Yg,Zg]=ndgrid(x,y,z); 
M=numel(Xg);
Ex4=zeros(Nx+1,Ny+1,Nz+1,N_frame); 
Ey4=Ex4; 
Ez4=Ex4; 
Hx4=Ex4; 
Hy4=Ex4; 
Hz4=Ex4;

for k=1:N_frame
    tk=t_all(k);
    Xq=[Xg(:),Yg(:),Zg(:), tk*ones(M,1)];
    Xnq=(Xq-X_mean)./X_std;
    Yraw=predict(net,dlarray(Xnq','CB'));
    Yw = forward_wrap_gate_split(Yraw, dlarray(Xnq','CB'), X_mean, X_std, Lx,Ly,Lz, T_max, T_gate, sigma);
    Y = gather(extractdata(Yw));
    Ex4(:,:,:,k)=reshape(Y(1,:),Nx+1,Ny+1,Nz+1);
    Ey4(:,:,:,k)=reshape(Y(2,:),Nx+1,Ny+1,Nz+1);
    Ez4(:,:,:,k)=reshape(Y(3,:),Nx+1,Ny+1,Nz+1);
    Hx4(:,:,:,k)=reshape(Y(4,:),Nx+1,Ny+1,Nz+1);
    Hy4(:,:,:,k)=reshape(Y(5,:),Nx+1,Ny+1,Nz+1);
    Hz4(:,:,:,k)=reshape(Y(6,:),Nx+1,Ny+1,Nz+1);
end

EM=struct('Ex',Ex4,'Ey',Ey4,'Ez',Ez4,'Hx',Hx4,'Hy',Hy4,'Hz',Hz4, ...
          'x',x,'y',y,'z',z,'t',t_all,'info',struct('note','PEC-wrap + split time-gates + early anchors (v5)'));
save('PINNs_3D.mat','EM','-v7.3');
figure(figTotal); 
saveas(figTotal,'Loss_PINNs.png');

%%  Slice movies (mid-z) 
mid_z=floor(Nz/2)+1; 
zmid=z(mid_z);
Exs=squeeze(Ex4(:,:,mid_z,:)); 
Eys=squeeze(Ey4(:,:,mid_z,:)); 
Ezs=squeeze(Ez4(:,:,mid_z,:));
Hxs=squeeze(Hx4(:,:,mid_z,:)); 
Hys=squeeze(Hy4(:,:,mid_z,:)); 
Hzs=squeeze(Hz4(:,:,mid_z,:));
save_component_movie(Exs,x,y,zmid,t_all,'Ex_evolution.gif','Ex_evolution.mp4','Ex');
save_component_movie(Eys,x,y,zmid,t_all,'Ey_evolution.gif','Ey_evolution.mp4','Ey');
save_component_movie(Ezs,x,y,zmid,t_all,'Ez_evolution.gif','Ez_evolution.mp4','Ez');
save_component_movie(Hxs,x,y,zmid,t_all,'Hx_evolution.gif','Hx_evolution.mp4','Hx');
save_component_movie(Hys,x,y,zmid,t_all,'Hy_evolution.gif','Hy_evolution.mp4','Hy');
save_component_movie(Hzs,x,y,zmid,t_all,'Hz_evolution.gif','Hz_evolution.mp4','Hz');

%%  Local functions 
function Xp = sample_phys_points_v5(N, bl_ratio, bl_th, Lx,Ly,Lz, Tspan)
% SAMPLE_PHYS_POINTS Interior + boundary-layer collocation with early-time focus.
% Output: Xp [N x 4], columns = (x,y,z,t).
Nu = round(N*(1-bl_ratio)); 
Nb = N-Nu;

% early-time focus: 0–0.3T (60%), 0.3–0.6T (30%), 0.6–1.0T (10%)
r1=0.60; 
r2=0.30; 
r3=0.10;
t1 = Tspan*(0.0 + 0.3*rand(round(Nu*r1),1));
t2 = Tspan*(0.3 + 0.3*rand(round(Nu*r2),1));
t3 = Tspan*(0.6 + 0.4*rand(Nu - numel(t1)-numel(t2),1));
tu = [t1;t2;t3];
Xu=[Lx*rand(Nu,1), Ly*rand(Nu,1), Lz*rand(Nu,1), tu];

% boundary-layer points: distance to walls < bl_th
Xb=zeros(Nb,4); 
c=0;
while c<Nb
    k=min(Nb-c,4000);
    tb = Tspan*rand(k,1);
    Xc=[Lx*rand(k,1),Ly*rand(k,1),Lz*rand(k,1), tb];
    d=min([Xc(:,1),Lx-Xc(:,1),Xc(:,2),Ly-Xc(:,2),Xc(:,3),Lz-Xc(:,3)],[],2);
    pick=d<bl_th; 
    n=sum(pick);
    if n>0, Xb(c+1:c+n,:)=Xc(pick,:); c=c+n; end
end
Xp=[Xu;Xb];
end

function Xf = sample_faces(n, Lx,Ly,Lz,T)
% SAMPLE_FACES  Uniform samples on six faces, for diagnostics/normalisation.
r=@(m,a,b)a+(b-a).*rand(m,1); m=ceil(n/6);
Xf=[ [zeros(m,1),r(m,0,Ly),r(m,0,Lz),r(m,0,T)];
     [Lx*ones(m,1),r(m,0,Ly),r(m,0,Lz),r(m,0,T)];
     [r(m,0,Lx),zeros(m,1),r(m,0,Lz),r(m,0,T)];
     [r(m,0,Lx),Ly*ones(m,1),r(m,0,Lz),r(m,0,T)];
     [r(m,0,Lx),r(m,0,Ly),zeros(m,1),r(m,0,T)];
     [r(m,0,Lx),r(m,0,Ly),Lz*ones(m,1),r(m,0,T)] ];
end

function Yw = forward_wrap_gate_split(Yraw, Xn, Xmean, Xstd, Lx,Ly,Lz, Tspan, T_gate, sigma)
% FORWARD_WRAP_GATE_SPLIT  Output transform + split time gates (hard PEC + IC).
% Gates: Ez uses smoothstep, Ex/Ey quadratic, H linear.
Exr=Yraw(1,:); 
Eyr=Yraw(2,:); 
Ezr=Yraw(3,:); 
Hxr=Yraw(4,:); 
Hyr=Yraw(5,:); 
Hzr=Yraw(6,:);
x = Xstd(1)*Xn(1,:)+Xmean(1);
y = Xstd(2)*Xn(2,:)+Xmean(2);
z = Xstd(3)*Xn(3,:)+Xmean(3);
t = Xstd(4)*Xn(4,:)+Xmean(4);

u = max(0, min(1, t./T_gate));
sEz = 3*u.^2 - 2*u.^3;    % smoothstep
sEt = u.^2;               % Ex/Ey
sH = u;                   % H

Sx=(x.*(Lx-x))/((Lx/2)^2);
Sy=(y.*(Ly-y))/((Ly/2)^2);
Sz=(z.*(Lz-z))/((Lz/2)^2);

Ez0 = exp(-((x-Lx/2).^2+(y-Ly/2).^2+(z-Lz/2).^2)/(2*sigma^2));
Ez0 = (Sx.*Sy).*Ez0;

Ex = (Sy.*Sz).*( sEt .* Exr );
Ey = (Sx.*Sz).*( sEt .* Eyr );
Ez = Ez0 + (Sx.*Sy).*( sEz .* Ezr );
Hx = Sx .* ( sH .* Hxr );
Hy = Sy .* ( sH .* Hyr );
Hz = Sz .* ( sH .* Hzr );

Yw = [Ex;Ey;Ez;Hx;Hy;Hz];
end

function [cx_hat, cy_hat, cz_hat] = curl_E0_hat_wrapped(x,y,z,Lx,Ly,Lz,sigma)
% CURL_E0_HAT_WRAPPED  Compute Lref*(Delta×E0) for wrapped Ez0 at t=0 in hat variables.
Sx=(x.*(Lx-x))/((Lx/2)^2);   
dSx = (Lx - 2*x)/((Lx/2)^2);
Sy=(y.*(Ly-y))/((Ly/2)^2);   
dSy = (Ly - 2*y)/((Ly/2)^2);
Ez0 = exp(-((x-Lx/2).^2+(y-Ly/2).^2+(z-Lz/2).^2)/(2*sigma^2));
dEzdx = -((x-Lx/2)/sigma^2).*Ez0;
dEzdy = -((y-Ly/2)/sigma^2).*Ez0;
dE0z_dx = Sy.*(dSx.*Ez0 + Sx.*dEzdx);
dE0z_dy = Sx.*(dSy.*Ez0 + Sy.*dEzdy);
Lref = Lx;
cx_hat = Lref * dE0z_dy;
cy_hat = -Lref * dE0z_dx;
cz_hat = zeros(size(x),'like',x);
end

function [loss,grads,Ld,Lp,Ldiv,stats] = loss_Maxwell_PEC_splitgates_anchor( ...
    net, X_dl, Y_dl, physMask, Xmean,Xstd, Lx,Ly,Lz, eps_in, ...
    c0, eps0, eta0, alpha_faraday, ...
    lam_data, lam_phys, lam_div, lam_bc, ...
    sigma, Tspan, T_gate, ...
    W_CURL0, N_ANC_H, N_ANC_E, T_anchor, W_Hanc, W_Eanc)

%  forward raw to wrap+split gates 
Yraw = forward(net,X_dl);
Yw = forward_wrap_gate_split(Yraw, X_dl, Xmean, Xstd, Lx,Ly,Lz, Tspan, T_gate, sigma);
Ex=Yw(1,:); 
Ey=Yw(2,:); 
Ez=Yw(3,:); 
Hx=Yw(4,:); 
Hy=Yw(5,:); 
Hz=Yw(6,:);

%  coords (denorm) 
x=Xstd(1)*X_dl(1,:)+Xmean(1);
y=Xstd(2)*X_dl(2,:)+Xmean(2);
z=Xstd(3)*X_dl(3,:)+Xmean(3);
t=Xstd(4)*X_dl(4,:)+Xmean(4);

%  data loss 
mask = ~isnan(Y_dl);
R = Yw - Y_dl; 
R(~mask)=0; 
denom=sum(mask(:))+eps;
Ld = sum(R.^2,'all')/denom;

%  scales (hat-variables) 
Lref=Lx; 
Tref=Lref/c0;
ax=Lref/Xstd(1); 
ay=Lref/Xstd(2); 
az=Lref/Xstd(3); 
at=Tref/Xstd(4);

%  first derivatives 
dEx = dlgradient(sum(Ex), X_dl, 'EnableHigherDerivatives', true);
dEy = dlgradient(sum(Ey), X_dl, 'EnableHigherDerivatives', true);
dEz = dlgradient(sum(Ez), X_dl, 'EnableHigherDerivatives', true);
dEx_dx=ax*dEx(1,:); 
dEx_dy=ay*dEx(2,:); 
dEx_dz=az*dEx(3,:); 
dEx_dt=at*dEx(4,:);
dEy_dx=ax*dEy(1,:); 
dEy_dy=ay*dEy(2,:); 
dEy_dz=az*dEy(3,:); 
dEy_dt=at*dEy(4,:);
dEz_dx=ax*dEz(1,:); 
dEz_dy=ay*dEz(2,:); 
dEz_dz=az*dEz(3,:); 
dEz_dt=at*dEz(4,:);

Htx = eta0*Hx; 
Hty = eta0*Hy; 
Htz = eta0*Hz;
gHx = dlgradient(sum(Htx), X_dl, 'EnableHigherDerivatives', true);
gHy = dlgradient(sum(Hty), X_dl, 'EnableHigherDerivatives', true);
gHz = dlgradient(sum(Htz), X_dl, 'EnableHigherDerivatives', true);
dHtx_dx=ax*gHx(1,:); 
dHtx_dy=ay*gHx(2,:); 
dHtx_dz=az*gHx(3,:); 
dHtx_dt=at*gHx(4,:);
dHty_dx=ax*gHy(1,:); 
dHty_dy=ay*gHy(2,:); 
dHty_dz=az*gHy(3,:); 
dHty_dt=at*gHy(4,:);
dHtz_dx=ax*gHz(1,:); 
dHtz_dy=ay*gHz(2,:); 
dHtz_dz=az*gHz(3,:); 
dHtz_dt=at*gHz(4,:);

%  interior mask 
d2w=min(cat(1,x,(Lx-x),y,(Ly-y),z,(Lz-z)),[],1);
mask_in = gather(extractdata(d2w > eps_in));
phys_in = physMask & mask_in; 
if ~any(phys_in), phys_in=physMask; end
f=@(v) v(phys_in);

%  curls 
curlHtx = f( dHtz_dy - dHty_dz );
curlHty = f( dHtx_dz - dHtz_dx );
curlHtz = f( dHty_dx - dHtx_dy );
curlEx = f( dEz_dy - dEy_dz );
curlEy = f( dEx_dz - dEz_dx );
curlEz = f( dEy_dx - dEx_dy );

%  sources (no source, =0) 
Jx_over_eps0 = zeros(size(x),'like',x);
Jy_over_eps0 = zeros(size(x),'like',x);
Jz_over_eps0 = zeros(size(x),'like',x);

%  Ampere & Faraday residuals 
F1 = f(dEx_dt) - curlHtx - Tref*f(Jx_over_eps0);
F2 = f(dEy_dt) - curlHty - Tref*f(Jy_over_eps0);
F3 = f(dEz_dt) - curlHtz - Tref*f(Jz_over_eps0);
G1 = f(dHtx_dt) + curlEx;
G2 = f(dHty_dt) + curlEy;
G3 = f(dHtz_dt) + curlEz;
LAmp = mean(F1.^2+F2.^2+F3.^2,'all');         % raw
LFar = mean(G1.^2+G2.^2+G3.^2,'all');         % raw
LPDE = LAmp + alpha_faraday*LFar;             % PDE core + α*Faraday

%  divergence 
divE = f(dEx_dx + dEy_dy + dEz_dz);
divHt = f(dHtx_dx + dHty_dy + dHtz_dz);

% Time Gate: Lighter near t=0, heavier later on
u_all = max(0, min(1, (Xstd(4)*X_dl(4,:)+Xmean(4))./T_gate));
w_all = (3*u_all.^2 - 2*u_all.^3).^2;
w_phys = f(w_all);

betaH = 0.5;                                 % magnetic divergence is softer
Ldiv_rawE = mean(divE.^2, 'all');
Ldiv_rawH = mean(divHt.^2, 'all');
Ldiv = mean( w_phys .* ( divE.^2 + betaH*divHt.^2 ), 'all' );

%  t=0 derivative anchor：∂t H~ + curl E0 = 0 
if W_CURL0 > 0
    t_phys = gather(extractdata(Xstd(4)*X_dl(4,:)+Xmean(4)));
    tol = max(1e-15, 1e-12*(Lx/c0));
    idx0 = (~physMask) & (abs(t_phys) <= tol);
    if any(idx0)
        xi = (Xstd(1)*X_dl(1,idx0)+Xmean(1));
        yi = (Xstd(2)*X_dl(2,idx0)+Xmean(2));
        zi = (Xstd(3)*X_dl(3,idx0)+Xmean(3));
        [cx0,cy0,cz0] = curl_E0_hat_wrapped(xi,yi,zi,Lx,Ly,Lz,sigma);
        sel = @(v) v(idx0);
        zref = sel(dHtx_dt);
        cx0 = (0*zref) + dlarray(cx0(:)');
        cy0 = (0*zref) + dlarray(cy0(:)');
        cz0 = (0*zref) + dlarray(cz0(:)');
        L_der0 = mean( (sel(dHtx_dt)+cx0).^2 + (sel(dHty_dt)+cy0).^2 + (sel(dHtz_dt)+cz0).^2, 'all');
        LPDE = LPDE + W_CURL0 * L_der0;
    end
end

%  Early-time VALUE anchors（weight-driven） 
rmsHanc = dlarray(0);

% H anchor：H~(t_hat) ≈ - t_hat * curl_hat(E0)
if N_ANC_H > 0 && W_Hanc > 0
    rr=@(n,a,b) a+(b-a).*rand(n,1);
    XH = [ rr(N_ANC_H,0,Lx), rr(N_ANC_H,0,Ly), rr(N_ANC_H,0,Lz), rr(N_ANC_H,0,T_anchor) ];
    XnH = (XH - Xmean)./Xstd;  
    XdH = dlarray(XnH','CB');
    YrawH = forward(net,XdH);
    YwH = forward_wrap_gate_split(YrawH, XdH, Xmean, Xstd, Lx,Ly,Lz, Tspan, T_gate, sigma);
    HxH = YwH(4,:); 
    HyH = YwH(5,:); 
    HzH = YwH(6,:);
    HtxH = eta0*HxH; 
    HtyH = eta0*HyH; 
    HtzH = eta0*HzH;

    xi = dlarray(XH(:,1)'); 
    yi = dlarray(XH(:,2)'); 
    zi = dlarray(XH(:,3)'); 
    tH = dlarray(XH(:,4)');
    [cxH,cyH,czH] = curl_E0_hat_wrapped(xi,yi,zi,Lx,Ly,Lz,sigma);
    that = tH / Tref;
    L_Hval = mean( (HtxH + that.*cxH).^2 + (HtyH + that.*cyH).^2 + (HtzH + that.*czH).^2 , 'all');
    LPDE = LPDE + W_Hanc * L_Hval;
    rmsHanc = sqrt(L_Hval + eps);
end

% E anchor：E(t≈0) ≈ E0（so light）
if N_ANC_E > 0 && W_Eanc > 0
    rr=@(n,a,b) a+(b-a).*rand(n,1);
    XE = [ rr(N_ANC_E,0,Lx), rr(N_ANC_E,0,Ly), rr(N_ANC_E,0,Lz), rr(N_ANC_E,0,T_anchor) ];
    XnE = (XE - Xmean)./Xstd;  
    XdE = dlarray(XnE','CB');
    YrawE = forward(net,XdE);
    YwE = forward_wrap_gate_split(YrawE, XdE, Xmean, Xstd, Lx,Ly,Lz, Tspan, T_gate, sigma);
    ExE = YwE(1,:); 
    EyE = YwE(2,:); 
    EzE = YwE(3,:);

    xi = dlarray(XE(:,1)'); yi = dlarray(XE(:,2)'); zi = dlarray(XE(:,3)');
    Sx=(xi.*(Lx-xi))/((Lx/2)^2); Sy=(yi.*(Ly-yi))/((Ly/2)^2);
    Ez0 = exp(-((xi-Lx/2).^2+(yi-Ly/2).^2+(zi-Lz/2).^2)/(2*sigma^2));
    Ez0 = (Sx.*Sy).*Ez0;
    L_Eval = mean( (ExE-0).^2 + (EyE-0).^2 + (EzE - Ez0).^2 , 'all');
    LPDE = LPDE + W_Eanc * L_Eval;
end

%  total 
Lbc = dlarray(0);
loss = lam_data*Ld + lam_phys*LPDE + lam_div*Ldiv + lam_bc*Lbc;
grads = dlgradient(loss, net.Learnables);

rmsAmp=sqrt(LAmp);
rmsFar=sqrt(LFar);
rmsDiv=sqrt(Ldiv_rawE + Ldiv_rawH);
stats=[rmsAmp; rmsFar; rmsDiv; rmsHanc; LAmp; LFar; Ldiv_rawE; Ldiv_rawH];

Lp = LPDE;   % Return the total PDE terms (including curl0 and anchors)
end

function save_component_movie(slice3d,x,y,zmid,t_all,gifname,mp4name,label)
% SAVE_COMPONENT_MOVIE  Save |component| evolution (mid-z) to GIF and MP4.
% Always plots absolute value; color scale is [0, max(|V|)].

if numel(t_all) < 2, return; end

FPS = 30;

% always use absolute value
V = abs(slice3d);
vmax = max(V(:));
if vmax == 0, vmax = 1; end
cl = [0, vmax];   % non-symmetric color scale

fig = figure('Visible','off'); 
colormap(jet);

v = VideoWriter(mp4name,'MPEG-4'); 
v.FrameRate = FPS; 
open(v);

for k = 1:size(V,3)
    imagesc(x, y, V(:,:,k)'); 
    axis xy; colorbar; caxis(cl);
    title(sprintf('%s (abs) @ z=%.3f m, t=%.2f ns', label, zmid, t_all(k)*1e9));
    xlabel('x (m)'); ylabel('y (m)');

    fr = getframe(fig); 
    writeVideo(v, fr);

    [A, map] = rgb2ind(frame2im(fr), 256);
    if k == 1
        imwrite(A, map, gifname, 'gif', 'LoopCount', Inf, 'DelayTime', 1/FPS);
    else
        imwrite(A, map, gifname, 'gif', 'WriteMode', 'append', 'DelayTime', 1/FPS);
    end
end

close(v); 
close(fig);
end