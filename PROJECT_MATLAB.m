% Mini Project 3: Optimal Resource Allocation & Project Scheduling Using MATLAB
% Integrates: PERT -> CPM -> Linear Programming (linprog) -> Integer Assignment (intlinprog) -> Visualization
% Requires: Optimization Toolbox
clc; clear; close all;

%% ========================================================================
%  STEP 1: Define Software Development Tasks, Durations, Dependencies & Costs
%  ========================================================================
tasks = {
    'T1: Requirements & Scope', ...
    'T2: System Architecture', ...
    'T3: Database & Schema', ...
    'T4: Backend Microservices', ...
    'T5: Frontend Web App', ...
    'T6: API Integration & QA', ...
    'T7: Security & Load Testing', ...
    'T8: Cloud Deployment'
};
N = length(tasks);

% Three-point PERT estimates (Optimistic a, Most Likely m, Pessimistic b) in days
a = [2, 3, 2, 4, 3, 3, 1, 1];
m = [3, 4, 3, 6, 5, 4, 2, 2];
b = [4, 7, 4, 10, 8, 6, 4, 3];

% Crash limits (minimum possible days) & Cost rates ($/day)
min_dur       = [2, 3, 2, 4, 3, 3, 1, 1]; % Crashed duration limits
normal_cost   = [1200, 2000, 1500, 3600, 2800, 2000, 1400, 1000]; % Base cost ($)
crash_slope   = [500,  700,  600,  900,  750,  650,  800,  600];  % Extra cost per day crashed ($/day)
req_devs      = [2, 3, 2, 4, 3, 3, 2, 2]; % Developers needed per task

% Precedence Dependencies: [Predecessor, Successor]
deps = [
    1, 2;  % T1 -> T2
    2, 3;  % T2 -> T3
    2, 4;  % T2 -> T4
    2, 5;  % T2 -> T5
    3, 4;  % T3 -> T4
    4, 6;  % T4 -> T6
    5, 6;  % T5 -> T6
    4, 7;  % T4 -> T7
    6, 8;  % T6 -> T8
    7, 8   % T7 -> T8
];
num_deps = size(deps, 1);

%% ========================================================================
%  STEP 6 (Executed Early to Feed CPM): PERT Estimates for Uncertain Durations
%  ========================================================================
% Expected Duration: te = (a + 4m + b) / 6
% Standard Deviation: sigma = (b - a) / 6
te    = (a + 4*m + b) / 6;
sigma = (b - a) / 6;
var_t = sigma.^2;

%% ========================================================================
%  STEP 5: Calculate Critical Path & Project Completion Time Using CPM
%  ========================================================================
ES = zeros(1, N); % Earliest Start
EF = zeros(1, N); % Earliest Finish

% Forward Pass (topological order assumed 1..N)
for i = 1:N
    preds = deps(deps(:, 2) == i, 1);
    if isempty(preds)
        ES(i) = 0;
    else
        ES(i) = max(EF(preds));
    end
    EF(i) = ES(i) + te(i);
end

project_duration_PERT = max(EF);

% Backward Pass
LF = project_duration_PERT * ones(1, N); % Latest Finish
LS = zeros(1, N);                        % Latest Start

for i = N:-1:1
    succs = deps(deps(:, 1) == i, 2);
    if ~isempty(succs)
        LF(i) = min(LS(succs));
    end
    LS(i) = LF(i) - te(i);
end

slack = round(LS - ES, 4);
is_critical = (slack == 0);
critical_tasks = find(is_critical);

% PERT Project Variance & Probability of meeting a target deadline (e.g., 21 days)
crit_std = sqrt(sum(var_t(critical_tasks)));
target_deadline = 21.0;
z_score = (target_deadline - project_duration_PERT) / crit_std;
prob_on_time = normcdf(z_score) * 100;

fprintf('=========================================================================\n');
fprintf('STEP 5 & 6: PERT & CRITICAL PATH METHOD (CPM) ANALYSIS\n');
fprintf('=========================================================================\n');
fprintf('%-28s %-8s %-8s %-8s %-8s %-8s %-10s\n', 'Task', 'PERT(te)', 'ES', 'EF', 'LS', 'LF', 'Slack');
fprintf('-------------------------------------------------------------------------\n');
for i = 1:N
    crit_tag = '';
    if is_critical(i), crit_tag = ' [CRIT]'; end
    fprintf('%-28s %-8.2f %-8.2f %-8.2f %-8.2f %-8.2f %-6.2f%s\n', ...
        tasks{i}, te(i), ES(i), EF(i), LS(i), LF(i), slack(i), crit_tag);
end
fprintf('-------------------------------------------------------------------------\n');
fprintf('Expected Completion Time (PERT/CPM): %.2f days (Std Dev = %.2f days)\n', project_duration_PERT, crit_std);
fprintf('Probability of finishing within %.1f days: %.1f%%\n\n', target_deadline, prob_on_time);

%% ========================================================================
%  STEP 2 & 3: Minimize Total Cost Under Resource/Deadline Constraints via linprog()
%  ========================================================================
% Problem: Time-Cost Trade-off LP.
% Suppose the client enforces a strict target deadline (e.g., 19.0 days instead of 21.17 days).
% Decision variables:
%   x(1..N)     = start time of task i (t_i)
%   x(N+1..2N)  = days crashed on task i (y_i), where actual_dur_i = te(i) - y_i
%   x(2N+1)     = total project completion time (T_proj)
%
% Objective: Minimize Total Cost = sum(normal_cost) + sum(crash_slope(i) * y_i)

forced_deadline = 19.0;
num_lp_vars = 2*N + 1;

% Objective vector f (minimize sum of crash costs; normal_cost is constant)
f_lp = [zeros(N, 1); crash_slope(:); 0];

% Inequality constraints A*x <= b:
% 1. Precedence: t_j >= t_i + (te_i - y_i)  -->  t_i - t_j - y_i <= -te_i
A_prec = zeros(num_deps, num_lp_vars);
b_prec = zeros(num_deps, 1);
for d = 1:num_deps
    u = deps(d, 1);
    v = deps(d, 2);
    A_prec(d, u)     =  1;
    A_prec(d, v)     = -1;
    A_prec(d, N + u) = -1;
    b_prec(d)        = -te(u);
end

% 2. Completion time: T_proj >= t_i + (te_i - y_i)  -->  t_i - y_i - T_proj <= -te_i
A_end = zeros(N, num_lp_vars);
b_end = zeros(N, 1);
for i = 1:N
    A_end(i, i)       =  1;
    A_end(i, N + i)   = -1;
    A_end(i, 2*N + 1) = -1;
    b_end(i)          = -te(i);
end

A_lp = [A_prec; A_end];
b_lp = [b_prec; b_end];

% Bounds: 0 <= t_i <= forced_deadline, 0 <= y_i <= (te_i - min_dur_i), T_proj <= forced_deadline
max_crash = max(0, te - min_dur);
lb_lp = [zeros(N, 1); zeros(N, 1); 0];
ub_lp = [forced_deadline * ones(N, 1); max_crash(:); forced_deadline];

lp_opts = optimoptions('linprog', 'Display', 'off');
[x_lp, extra_crash_cost, exit_lp] = linprog(f_lp, A_lp, b_lp, [], [], lb_lp, ub_lp, lp_opts);

opt_starts_lp = x_lp(1:N);
opt_crash_lp  = x_lp(N+1:2*N);
opt_durs_lp   = te(:) - opt_crash_lp;
total_proj_cost = sum(normal_cost) + extra_crash_cost;

fprintf('=========================================================================\n');
fprintf('STEP 2 & 3: LINEAR PROGRAMMING (linprog) TIME-COST OPTIMIZATION\n');
fprintf('=========================================================================\n');
fprintf('Target Forced Deadline: %.2f days | Minimum Total Project Cost: $%.2f\n', forced_deadline, total_proj_cost);
fprintf('Base Cost: $%.2f | Optimal Crashing Cost: $%.2f\n', sum(normal_cost), extra_crash_cost);
for i = 1:N
    if opt_crash_lp(i) > 1e-3
        fprintf('  -> Crash %-26s by %.2f days (New Dur: %.2f d, Cost: +$%.2f)\n', ...
            tasks{i}, opt_crash_lp(i), opt_durs_lp(i), opt_crash_lp(i)*crash_slope(i));
    end
end
fprintf('\n');

%% ========================================================================
%  STEP 4: Model Discrete Task-to-Developer Allocation Using intlinprog()
%  ========================================================================
% Assign 8 software developers (D1..D8) to the 8 tasks (1-to-1 lead assignment)
% minimizing total skill-mismatch / hourly labor cost matrix C(dev, task).
devs = {'Dev1 (Architect)', 'Dev2 (Sr. Backend)', 'Dev3 (Sr. Frontend)', 'Dev4 (Fullstack)', ...
        'Dev5 (QA Lead)',   'Dev6 (SecOps)',      'Dev7 (DB Admin)',     'Dev8 (DevOps)'};
M = length(devs);

% Cost matrix C(dev, task) in $ based on developer hourly rate & skill efficiency
rng(42);
C_assign = [
    1100, 1800, 1400, 3400, 2900, 2100, 1500, 1100; % Dev1 (Architect)
    1300, 2100, 1500, 3100, 3200, 1900, 1400, 1200; % Dev2 (Sr. Backend)
    1250, 2400, 1800, 3800, 2400, 1850, 1700, 1300; % Dev3 (Sr. Frontend)
    1200, 2200, 1600, 3300, 2600, 1800, 1600, 1150; % Dev4 (Fullstack)
    1350, 2500, 1750, 3700, 2900, 1650, 1450, 1250; % Dev5 (QA Lead)
    1400, 2300, 1700, 3500, 3100, 2000, 1200, 1050; % Dev6 (SecOps)
    1300, 2150, 1250, 3350, 3000, 2050, 1550, 1200; % Dev7 (DB Admin)
    1350, 2250, 1650, 3450, 3050, 1950, 1350, 900   % Dev8 (DevOps)
];

% Binary decision variables z(d, t) flattened column-wise (M*N variables)
f_int = C_assign(:);
intcon = 1:(M*N);
lb_int = zeros(M*N, 1);
ub_int = ones(M*N, 1);

% Equality Constraints:
% 1. Each task gets exactly 1 lead developer (N equations)
% 2. Each developer is assigned to at most/exactly 1 lead role (M equations)
Aeq_int = zeros(M + N, M*N);
beq_int = ones(M + N, 1);

for t = 1:N
    for d = 1:M
        idx = (t - 1)*M + d;
        Aeq_int(t, idx) = 1;      % Task t constraint
        Aeq_int(N + d, idx) = 1;  % Dev d constraint
    end
end

int_opts = optimoptions('intlinprog', 'Display', 'off');
[z_opt, min_assign_cost] = intlinprog(f_int, intcon, [], [], Aeq_int, beq_int, lb_int, ub_int, int_opts);
Z_mat = reshape(round(z_opt), [M, N]);

fprintf('=========================================================================\n');
fprintf('STEP 4: INTEGER LINEAR PROGRAMMING (intlinprog) TASK LEAD ASSIGNMENT\n');
fprintf('=========================================================================\n');
fprintf('Optimal Lead Assignment Cost: $%.2f\n', min_assign_cost);
for t = 1:N
    assigned_dev = find(Z_mat(:, t) == 1);
    fprintf('  %-28s -> %-20s ($%d)\n', tasks{t}, devs{assigned_dev}, C_assign(assigned_dev, t));
end

%% ========================================================================
%  STEP 7: Display the Schedule, Critical Path & Costs Using MATLAB Plots
%  ========================================================================
figure('Name', 'Software Project Scheduling & Optimization Dashboard', 'NumberTitle', 'off', 'Position', [100, 100, 1150, 680]);

% --- Subplot 1: PERT/CPM Gantt Chart Highlighting Critical Path ---
subplot(2, 2, [1, 2]);
hold on;
for i = 1:N
    if is_critical(i)
        bar_color = [0.85, 0.25, 0.25]; % Red for Critical Path
        edge_color = 'k';
    else
        bar_color = [0.25, 0.55, 0.85]; % Blue for Non-Critical Tasks
        edge_color = 'k';
    end
    
    % Plot expected task bar
    rectangle('Position', [ES(i), N - i + 0.6, te(i), 0.75], ...
              'FaceColor', bar_color, 'EdgeColor', edge_color, 'LineWidth', 1.1);
          
    % Plot available slack as a dashed extension box
    if slack(i) > 0
        rectangle('Position', [EF(i), N - i + 0.75, slack(i), 0.45], ...
                  'FaceColor', [0.9, 0.9, 0.9], 'EdgeColor', [0.4 0.4 0.4], 'LineStyle', '--');
    end
    
    assigned_dev = find(Z_mat(:, i) == 1);
    label_str = sprintf('%.1fd | %s', te(i), strtok(devs{assigned_dev}));
    text(ES(i) + te(i)/2, N - i + 0.97, label_str, ...
         'HorizontalAlignment', 'center', 'Color', 'w', 'FontWeight', 'bold', 'FontSize', 8);
end

% Invisible bars for clean legend
p1 = patch(NaN, NaN, [0.85, 0.25, 0.25]);
p2 = patch(NaN, NaN, [0.25, 0.55, 0.85]);
p3 = patch(NaN, NaN, [0.9, 0.9, 0.9], 'LineStyle', '--');
legend([p1, p2, p3], {'Critical Path Task', 'Non-Critical Task', 'Available Slack'}, 'Location', 'southeast');

yticks(1:N);
yticklabels(fliplr(tasks));
xlim([0, project_duration_PERT + 1]);
ylim([0.4, N + 0.6]);
grid on;
title(sprintf('PERT/CPM Project Schedule & Lead Assignment (Expected Completion = %.2f Days)', project_duration_PERT));
xlabel('Timeline (Days)');

% --- Subplot 3: LP Time-Cost Crashing Comparison ---
subplot(2, 2, 3);
bar_data = [te(:), opt_durs_lp(:)];
b_chart = bar(bar_data, 'grouped');
b_chart(1).FaceColor = [0.3, 0.6, 0.8];
b_chart(2).FaceColor = [0.2, 0.75, 0.45];
xticks(1:N);
xticklabels({'T1','T2','T3','T4','T5','T6','T7','T8'});
ylabel('Duration (Days)');
title(sprintf('LP Schedule Compression (21.17d -> %.1fd)', forced_deadline));
legend('PERT Expected Duration', 'LP Crashed Duration', 'Location', 'northwest');
grid on;

% --- Subplot 4: PERT Completion Probability Curve (Normal CDF) ---
subplot(2, 2, 4);
x_days = linspace(project_duration_PERT - 4*crit_std, project_duration_PERT + 4*crit_std, 200);
cdf_vals = normcdf(x_days, project_duration_PERT, crit_std) * 100;
plot(x_days, cdf_vals, 'b-', 'LineWidth', 2);
hold on;
xline(target_deadline, 'r--', 'LineWidth', 1.5);
plot(target_deadline, prob_on_time, 'ro', 'MarkerFaceColor', 'r');
text(target_deadline + 0.15, prob_on_time - 8, sprintf('%.1f%% @ %.0fd', prob_on_time, target_deadline), 'Color', 'r', 'FontWeight', 'bold');
grid on;
title('PERT Completion Probability Distribution');
xlabel('Project Completion Time (Days)');
ylabel('Cumulative Probability (%)');
ylim([0, 105]);