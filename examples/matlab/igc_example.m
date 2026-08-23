% examples/matlab/igc_example.m — minimal MATLAB caller.
%
% Build the library first:
%     julia --project=build build/build_library.jl
%
% MATLAB needs both the shared library and the header. Adjust LIBDIR for
% your platform (.so on Linux, .dylib on macOS, .dll on Windows).

LIBDIR = fullfile(fileparts(fileparts(pwd)), 'lib');
HDR    = fullfile(LIBDIR, 'include', 'igc.h');
switch computer('arch')
    case 'glnxa64', LIB = fullfile(LIBDIR,'lib','libinsulinglucosecontrol.so');
    case 'maci64',  LIB = fullfile(LIBDIR,'lib','libinsulinglucosecontrol.dylib');
    otherwise,      LIB = fullfile(LIBDIR,'bin','insulinglucosecontrol.dll');
end

if ~libisloaded('insulinglucosecontrol')
    loadlibrary(LIB, HDR, 'alias', 'insulinglucosecontrol');
end
cleanup = onCleanup(@() unloadlibrary('insulinglucosecontrol'));

% ── version ──
buf = blanks(64);
[n, ver] = calllib('insulinglucosecontrol','igc_version', buf, int32(64));
fprintf('IGC ABI version %s\n', ver(1:n));

% ── create a 70 kg Hovorka patient ──
hp = libpointer('int32Ptr', int32(0));
rc = calllib('insulinglucosecontrol','igc_model_create', ...
             'hovorka', 'BW', [70.0], int32(1), hp);
assert(rc == 0, 'igc_model_create failed (rc=%d)', rc);
h = hp.Value;

nxp = libpointer('int32Ptr', int32(0));
calllib('insulinglucosecontrol','igc_state_count', h, nxp);
nx = double(nxp.Value);

% ── BUILD x BY NAME. The storage order is NOT the published order. ──
x = zeros(nx,1);
for i = 1:nx
    nb = blanks(32);
    [n, nm] = calllib('insulinglucosecontrol','igc_state_name', ...
                      h, int32(i), nb, int32(32));
    name = nm(1:n);
    switch name
        case 'Q1',  x(i) = 100.0;
        case 'Q2',  x(i) = 100.0;
        case 'I_t', x(i) = 5.0;
    end
    fprintf('  [%d] %-5s = %g\n', i, name, x(i));
end

gp = libpointer('doublePtr', 0);
calllib('insulinglucosecontrol','igc_observable', h, 'G_t', x, int32(nx), gp);
fprintf('initial glucose: %.4f mmol/L\n', gp.Value);

% ── six hours of open-loop basal ──
outp = libpointer('doublePtr', zeros(nx,1));
for k = 0:71
    rc = calllib('insulinglucosecontrol','igc_advance_n', h, x, int32(nx), ...
                 10.0, int32(1), 0.0, int32(1), k*5.0, 5.0, outp);
    assert(rc == 0, 'igc_advance_n failed (rc=%d)', rc);
    x = outp.Value;
end
calllib('insulinglucosecontrol','igc_observable', h, 'G_t', x, int32(nx), gp);
fprintf('glucose after 6 h: %.4f mmol/L\n', gp.Value);

calllib('insulinglucosecontrol','igc_model_release', h);
