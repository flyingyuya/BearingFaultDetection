function [data_struct] = DataLoad(exp, rpm, inch, locat)
%Function for Load CWRU Dataset
% 
% WARNING: The folder directory should be in the following structure:
% BearingFailure
%             |------Datasets
%             |              |------CWRU
%             |                           |-----12DriveEndFault
%             |                           |                  |-------1730
%             |                           |                  |-------1750
%             |                           |                  |-------1772
%             |                           |                  |-------1797
%             |                           |-----NormalBaseline
%             |                                              |-------1730
%             |                                              |-------1750
%             |                                              |-------1772
%             |                                              |-------1797
%             |------ICEEMDAN
%                            |------emd.m
%                            |------iceemdan.m
%                            |------DataLoad.m
%                            |------DataSave.m
%                            |------main.m
%
% -------------------------------------------------------------------------
% Date: Sep. 2,2025
% Authors:
% For problems with the code, please contact the authors:  
% 
% -------------------------------------------------------------------------
%  This version was run on Matlab R2021a
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

faultDir = fullfile('..',  'Datasets',  'CWRU',  exp{1},  rpm);
normalDir = fullfile('..',  'Datasets',  'CWRU',  exp{2},  rpm);

keys = {}; % 存储匹配到的字段名称
is_normal = false; % 确保 'Normal' 数据只处理一次
% -----------------------------------------------------------------------
% The first loop
% 依次读取数据并找到想要的字段名称
fprintf('--- Collecting keys from .mat files ---\n');
for j = 1:length(inch)
    for k = 1:length(locat)
        if strcmp(locat{k}, 'Normal') && ~is_normal
            fpath = fullfile(normalDir, [locat{k}, '.mat']);
            data = load(fpath);
            
            fieldNames = fieldnames(data);
            idx_key = find(contains(fieldNames, 'DE_time'), 1); % 找到第一个匹配的索引
            keys{end+1} = fieldNames{idx_key}; % 将键添加到 cell array
            
            is_normal = true; % 标记 'Normal' 数据已处理
            fprintf('Loaded keys from: %s\n', fpath);
        elseif strcmp(locat{k}, 'Normal') && is_normal
             continue; % 若 'Normal' 数据已处理，则跳过
        else
            fpath = fullfile(faultDir, [inch{j}, '-', locat{k}, '.mat']);
            data = load(fpath);
            
            fieldNames = fieldnames(data);
            idx_key = find(contains(fieldNames, 'DE_time'), 1); % 找到第一个匹配的索引
            keys{end+1} = fieldNames{idx_key}; % 将键添加到 cell array
            
            fprintf('Loaded keys from: %s\n', fpath);
        end
    end
end
% ------------------------------------------------------------------------
data_struct = struct(); 
idx = 1;
is_normal = false;

% The second loop
% 依次读取数据并找到想要的字段名称
fprintf('\n--- Loading data into structure ---\n');
for j = 1:length(inch)
    for k = 1:length(locat)
        if strcmp(locat{k}, 'Normal') && ~is_normal
            fpath = fullfile(normalDir, [locat{k}, '.mat']);
            data = load(fpath);
            
            temp_data = data.(keys{idx})(:); 
            % MATLAB中 (:) 操作符用于展平数组，然后取前 119808 个元素
            col_name = locat{k};
            data_struct.(col_name) = temp_data(1: 119808);
%             for q = 1:2
%                 col_name = [locat{k}, num2str(q)];
%                 data_struct.(col_name) = temp_data(119808*(q-1)+1: 119808*q);
%             end
            
            is_normal = true;
            idx = idx + 1;
        elseif strcmp(locat{k}, 'Normal') && is_normal
             continue; % 若 'Normal' 数据已处理，则跳过
        else
            fpath = fullfile(faultDir, [inch{j}, '-', locat{k}, '.mat']);
            data = load(fpath);
            
            col_name = [locat{k}, '_', strrep(inch{j}, '0.', '')];
            temp_data = data.(keys{idx})(:);
            data_struct.(col_name) = temp_data(1: 119808);
            
            idx = idx + 1;
        end
    end
end

end

