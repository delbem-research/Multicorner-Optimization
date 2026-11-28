function [F, CV] = evaluate_platemo(name, M, X)
% Evaluate the rows of X (already in the problem's scale) on PlatEMO problem 'name' with M
% objectives. Returns the objectives F and the total constraint violation CV (zero if feasible).
% The problem object is kept between calls, so that it is not rebuilt every generation.
    persistent problems
    if isempty(problems)
        problems = containers.Map();
    end
    key = sprintf('%s_%d', name, M);
    if ~isKey(problems, key)
        problems(key) = feval(name, 'M', M);
    end
    Pro = problems(key);
    Pop = Pro.Evaluation(X);
    F = Pop.objs;
    C = Pop.cons;
    CV = sum(max(C, 0), 2);
end
