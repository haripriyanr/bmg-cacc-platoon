function P = load_params()
%LOAD_PARAMS Reads every parameter block exported from src/python/platoon/params.py.
%   P = load_params() returns a struct with fields VEHICLE, SPACING, SIM, CASH, LQR, COMMS, SENSORS.
%   The numbers come from data/params.json, so MATLAB and Python use the same values.
here = fileparts(mfilename('fullpath'));
json_path = fullfile(here, '..', 'data', 'params.json');
if ~isfile(json_path)
    error('load_params:missing', 'Run tools.export_params in src/python first: %s', json_path);
end
P = jsondecode(fileread(json_path));
end
