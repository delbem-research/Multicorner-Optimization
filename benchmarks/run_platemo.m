% Run the PlatEMO baseline algorithms on every instance and save the final population of each
% run to results/<algorithm>/<problem>_M<m>_r<run>.csv, one row per solution: the M objectives
% followed by the total constraint violation.
% Runs already saved are skipped, so the script can be interrupted and resumed.
algorithms = {@NSGAIII, @RVEA, @MOEAD, @ARMOEA, @ANSGAIII};
instances = {'DTLZ1',[3 5 10]; 'DTLZ2',[3 5 10]; 'DTLZ3',[3 5 10]; 'DTLZ4',[3 5 10]; 'DTLZ5',3; ...
             'MaF1',[3 5 10]; 'MaF2',[3 5 10]; 'MaF4',[3 5 10]; 'MaF5',[3 5 10]; 'MaF7',[3 5 10]; ...
             'WFG1',[3 5 10]; 'WFG2',[3 5 10]; 'IDTLZ1',[3 5 10]; 'DTLZ8',[3 5]; 'DTLZ9',[3 5]};
population  = containers.Map({3, 5, 10}, {91, 210, 275});
generations = containers.Map({3, 5, 10}, {500, 500, 750});
runs = 30;
% Split into parts: define part and parts before calling the script (run.sh does it).
% Runs are interleaved, so that each part gets a bit of every algorithm.
if ~exist('part', 'var') || ~exist('parts', 'var'), part = 1; parts = 1; end
task = 0;
for a = 1:numel(algorithms)
    alg = algorithms{a};
    folder = fullfile(fileparts(mfilename('fullpath')), 'results', func2str(alg));   % next to this script
    if ~isfolder(folder), mkdir(folder); end
    for i = 1:size(instances, 1)
        name = instances{i, 1};
        for M = instances{i, 2}
            N = population(M);
            maxFE = N * (generations(M) + 1);
            for r = 1:runs
                task = task + 1;
                if mod(task - 1, parts) ~= part - 1, continue; end      % not in this part
                path = fullfile(folder, sprintf('%s_M%d_r%02d.csv', name, M, r));
                if isfile(path), continue; end
                rng(r);
                [~, Obj, Con] = platemo('algorithm', alg, 'problem', str2func(name), 'M', M, 'N', N, 'maxFE', maxFE);
                temporary = [path '.tmp.csv'];      % write, then rename
                writematrix([Obj, sum(max(Con, 0), 2)], temporary);
                movefile(temporary, path);
            end
            fprintf('part %d: %s, %s, M = %d done\n', part, func2str(alg), name, M);
        end
    end
end
