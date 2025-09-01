clear; clc;

%% Physical constants (SI)
c0 = 3e8;              % speed of light (m/s)
mu0 = 4*pi*1e-7;        % permeability of free space (H/m)
eps0 = 1/(mu0*c0^2);     % permittivity of free space (F/m)

%% Domain and grid
Lx = 0.5; 
Ly = 0.25; 
Lz = 0.25;   % box size (m)
Nx = 50;  
Ny = 25;  
Nz = 25;      % grid counts per dimension
dx = Lx/Nx; 
dy = Ly/Ny; 
dz = Lz/Nz;

x = linspace(0, Lx, Nx+1);        % node coordinates
y = linspace(0, Ly, Ny+1);
z = linspace(0, Lz, Nz+1);

%% Time stepping (CFL-limited)
cfl = 0.99;
dt = cfl / (c0 * sqrt((1/dx^2)+(1/dy^2)+(1/dz^2)));
T_max = 2e-9;
Nt = ceil(T_max/dt);
t = (0:Nt)*dt;

%% Field arrays (Yee staggering)
Ex = zeros(Nx, Ny+1, Nz+1);
Ey = zeros(Nx+1, Ny, Nz+1);
Ez = zeros(Nx+1, Ny+1, Nz);
Hx = zeros(Nx+1, Ny, Nz);
Hy = zeros(Nx, Ny+1, Nz);
Hz = zeros(Nx, Ny, Nz+1);

%% Storage for time series (same shapes as above, plus time)
EMData.Ex = zeros(Nx, Ny+1, Nz+1, Nt+1);
EMData.Ey = zeros(Nx+1, Ny, Nz+1, Nt+1);
EMData.Ez = zeros(Nx+1, Ny+1, Nz, Nt+1);
EMData.Hx = zeros(Nx+1, Ny, Nz, Nt+1);
EMData.Hy = zeros(Nx, Ny+1, Nz, Nt+1);
EMData.Hz = zeros(Nx, Ny, Nz+1, Nt+1);

%% Initial condition: Ez wrapped Gaussian; other components zero
% Wrapping masks Sx,Sy enforce tangential E = 0 on x and y faces.
sigma = 6*dx;                          % same width as in PINNs
[Xe, Ye, Ze] = ndgrid(x, y, z(1:end-1));   % Ez lives on Nz planes
Sx = (Xe.*(Lx - Xe))/((Lx/2)^2);       % zero on x=0 and x=Lx
Sy = (Ye.*(Ly - Ye))/((Ly/2)^2);       % zero on y=0 and y=Ly
Ez = (Sx .* Sy) .* exp(-((Xe-Lx/2).^2 + (Ye-Ly/2).^2 + (Ze-Lz/2).^2)/(2*sigma^2));

% Ensure PEC at t=0 (redundant for wrapped Ez, but safe)
Ex(:, [1 end], :) = 0; 
Ex(:, :, [1 end]) = 0;
Ey([1 end], :, :) = 0; 
Ey(:, :, [1 end]) = 0;
Ez([1 end], :, :) = 0; 
Ez(:, [1 end], :) = 0;

%% Main FDTD loop
% Notes: Update order: store -> update H -> update E -> enforce PEC.
for n = 1:Nt+1
    % Record current fields
    EMData.Ex(:,:,:,n) = Ex;
    EMData.Ey(:,:,:,n) = Ey;
    EMData.Ez(:,:,:,n) = Ez;
    EMData.Hx(:,:,:,n) = Hx;
    EMData.Hy(:,:,:,n) = Hy;
    EMData.Hz(:,:,:,n) = Hz;

    if n > Nt, break; end

    % Update H (Faraday)
    for i = 1:Nx
        for j = 1:Ny
            for k = 1:Nz
                if i <= Nx && j <= Ny && k < Nz
                    Hx(i+1,j,k) = Hx(i+1,j,k) + (dt/mu0)*((Ey(i+1,j,k+1)-Ey(i+1,j,k))/dz ...
                                                          - (Ez(i+1,j+1,k)-Ez(i+1,j,k))/dy);
                end
                if i < Nx && j <= Ny && k < Nz
                    Hy(i,j+1,k) = Hy(i,j+1,k) + (dt/mu0)*((Ez(i+1,j+1,k)-Ez(i,j+1,k))/dx ...
                                                          - (Ex(i,j+1,k+1)-Ex(i,j+1,k))/dz);
                end
                if i < Nx && j < Ny && k <= Nz
                    Hz(i,j,k+1) = Hz(i,j,k+1) + (dt/mu0)*((Ex(i,j+1,k+1)-Ex(i,j,k+1))/dy ...
                                                          - (Ey(i+1,j,k+1)-Ey(i,j,k+1))/dx);
                end
            end
        end
    end

    % Update E (Ampere, no sources after t=0)
    for i = 1:Nx
        for j = 2:Ny
            for k = 2:Nz
                Ex(i,j,k) = Ex(i,j,k) + (dt/eps0)*((Hz(i,j,k)-Hz(i,j-1,k))/dy ...
                                                  - (Hy(i,j,k)-Hy(i,j,k-1))/dz);
            end
        end
    end
    for i = 2:Nx
        for j = 1:Ny
            for k = 2:Nz
                Ey(i,j,k) = Ey(i,j,k) + (dt/eps0)*((Hx(i,j,k)-Hx(i,j,k-1))/dz ...
                                                  - (Hz(i-1,j,k)-Hz(i,j,k))/dx);
            end
        end
    end
    for i = 2:Nx
        for j = 2:Ny
            for k = 1:Nz
                Ez(i,j,k) = Ez(i,j,k) + (dt/eps0)*((Hy(i,j,k)-Hy(i-1,j,k))/dx ...
                                                  - (Hx(i,j,k)-Hx(i,j-1,k))/dy);
            end
        end
    end

    % Enforce PEC on box walls (tangential E = 0 on all faces)
    Ex(:, [1 end], :) = 0; 
    Ex(:, :, [1 end]) = 0;
    Ey([1 end], :, :) = 0; 
    Ey(:, :, [1 end]) = 0;
    Ez([1 end], :, :) = 0; 
    Ez(:, [1 end], :) = 0;
end

%% Save results to mat
EMData.x = x; 
EMData.y = y; 
EMData.z = z; 
EMData.t = t;
EMData.info = struct('Nx',Nx,'Ny',Ny,'Nz',Nz,'Nt',Nt, ...
                     'dx',dx,'dy',dy,'dz',dz,'dt',dt, ...
                     'Lx',Lx,'Ly',Ly,'Lz',Lz,'units','SI');
save('FDTD_3D.mat','EMData','-v7.3');

%% Batch animations on the mid-z slice (absolute value)
make_anim(EMData.Ex, 'Ex_evolution_FDTD_Gaussian', x, y, z, t);
make_anim(EMData.Ey, 'Ey_evolution_FDTD_Gaussian', x, y, z, t);
make_anim(EMData.Ez, 'Ez_evolution_FDTD_Gaussian', x, y, z, t);
make_anim(EMData.Hx, 'Hx_evolution_FDTD_Gaussian', x, y, z, t);
make_anim(EMData.Hy, 'Hy_evolution_FDTD_Gaussian', x, y, z, t);
make_anim(EMData.Hz, 'Hz_evolution_FDTD_Gaussian', x, y, z, t);

%% Make animation for one component on the mid-z slice
function make_anim(comp, nameprefix, x, y, z, t)
    % Mid-z index detection for both Nz and Nz+1 layouts
    sz = size(comp);
    if sz(3) == numel(z)          % third dim equals Nz+1
        mid_k = floor((numel(z)-1)/2) + 1;
        z_mid_val = z(mid_k);
    else                          % third dim equals Nz
        mid_k = floor((numel(z)-2)/2) + 1;
        z_mid_val = z(mid_k);
    end

    slice2d = abs(squeeze(comp(:,:,mid_k,:)));   % absolute value
    vmax = max(slice2d(:)); 
    if vmax == 0, vmax = 1; end

    % MP4
    mp4name = sprintf('%s.mp4', nameprefix);
    v = VideoWriter(mp4name,'MPEG-4'); 
    v.FrameRate = 30; 
    open(v);
    f = figure('Visible','off'); 
    colormap(jet); 
    clim([0, vmax]);
    for n = 1:size(slice2d,3)
        imagesc(x, y, slice2d(:,:,n)'); 
        axis xy; 
        colorbar;
        title(sprintf('%s at z = %.3f m, t = %.2f ns', nameprefix, z_mid_val, t(n)*1e9));
        xlabel('x (m)'); 
        ylabel('y (m)');
        frame = getframe(f); 
        writeVideo(v, frame);
    end
    close(v); 
    close(f);

    % GIF
    gifname = sprintf('%s.gif', nameprefix);
    f = figure('Visible','off'); 
    colormap(jet); 
    clim([0, vmax]);
    for n = 1:size(slice2d,3)
        imagesc(x, y, slice2d(:,:,n)'); 
        axis xy; 
        colorbar;
        title(sprintf('%s at z = %.3f m, t = %.2f ns', nameprefix, z_mid_val, t(n)*1e9));
        xlabel('x (m)'); 
        ylabel('y (m)');
        frame = getframe(f); 
        im = frame2im(frame); 
        [A,map] = rgb2ind(im,256);
        if n == 1
            imwrite(A, map, gifname, 'gif', 'LoopCount', Inf, 'DelayTime', 0.02);
        else
            imwrite(A, map, gifname, 'gif', 'WriteMode', 'append', 'DelayTime', 0.02);
        end
    end
    close(f);
    fprintf('%s and %s saved.\n', mp4name, gifname);
end