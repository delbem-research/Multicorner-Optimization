% Save, for each instance: the variable bounds (bounds_<problem>_M<m>.csv, row 1 = lower bounds,
% row 2 = upper bounds) and a sample of the reference front (front_<problem>_M<m>.csv).
% Run once, with PlatEMO on the MATLAB path.
folder = fullfile(fileparts(mfilename('fullpath')), 'fronts');   % next to this script
if ~isfolder(folder), mkdir(folder); end
instances = {'DTLZ1',[3 5 10]; 'DTLZ2',[3 5 10]; 'DTLZ3',[3 5 10]; 'DTLZ4',[3 5 10]; 'DTLZ5',3; ...
             'MaF1',[3 5 10]; 'MaF2',[3 5 10]; 'MaF4',[3 5 10]; 'MaF5',[3 5 10]; 'MaF7',[3 5 10]; ...
             'WFG1',[3 5 10]; 'WFG2',[3 5 10]; 'IDTLZ1',[3 5 10]; 'DTLZ8',[3 5]; 'DTLZ9',[3 5]};
for i = 1:size(instances, 1)
    for M = instances{i, 2}
        name = instances{i, 1};
        Pro = feval(name, 'M', M);
        writematrix([Pro.lower; Pro.upper], fullfile(folder, sprintf('bounds_%s_M%d.csv', name, M)));
        PF = Pro.GetOptimum(10000);
        writematrix(PF, fullfile(folder, sprintf('front_%s_M%d.csv', name, M)));
        fprintf('%s, M = %d: D = %d, %d points on the front\n', name, M, Pro.D, size(PF, 1));
    end
end
