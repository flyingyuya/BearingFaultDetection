function DataSave(data, name, exp, rpm, inch, locat, obj, idx)
%Function for save processed CWRU dataset
% Args:
%   data  : data to save, type of "cell"
%   name  : current data name, type of "str"
%   exp   : 
%   rpm   : 
%   inch  : 
%   locat : 
%   obj   : the object of operation, type of "str"
%   idx   : the index of the IMF corresponding to each data in 'STFT' mode, type of "int"
%
% WARNING: The folder directory should be in the following structure:
% BearingFailure
%             |------Datasets
%             |              |------CWRU
%             |              |            |-----12DriveEndFault
%             |              |            |                  |-------1730
%             |              |            |                  |-------1750
%             |              |            |                  |-------1772
%             |              |            |                  |-------1797
%             |              |            |-----NormalBaseline
%             |              |                               |-------1730
%             |              |                               |-------1750
%             |              |                               |-------1772
%             |              |                               |-------1797
%             |              |
%             |              |------ProcessedCWRU
%             |                           |-----ICEEMDAN
%             |                           |                  |-----12DriveEndFault
%             |                           |                  |                  |-------1797
%             |                           |                  |-----NormalBaseline
%             |                           |                                     |-------1797
%             |                           |----------STFT
%             |                                              |-----12DriveEndFault
%             |                                              |                  |-------1797
%             |                                              |-----NormalBaseline
%             |                                                                 |-------1797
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
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if nargin < 8
    idx = 1;
end

if strcmp(obj, 'ICEEMDAN')
    baseDir = fullfile('..', 'Datasets', 'ProcessedCWRU', 'ICEEMDAN');

    faultDir = fullfile(baseDir,  exp{1},  rpm);
    normalDir = fullfile(baseDir,  exp{2},  rpm);

    % 故障数据目录
    if ~exist(faultDir, 'dir')
        mkdir(faultDir);
        fprintf('Created fault directory: %s\n', faultDir);
    else
        fprintf('Fault directory already exists: %s\n', faultDir);
    end

    % 正常数据目录
    if ~exist(normalDir, 'dir')
        mkdir(normalDir);
        fprintf('Created normal directory: %s\n', normalDir);
    else
        fprintf('Normal directory already exists: %s\n', normalDir);
    end
    % -----------------------------------------------------------------------

    % 根据当前数据名称确定正确的写入目录
    if strcmp(name, 'Normal')
        currentDir = normalDir;
    else
        currentDir = faultDir;
    end

    % 构造输出 .mat 文件的完整路径
    name_locat = locat{contains(locat, regexprep(name, '[^a-zA-Z]', ''))};
    if any(contains(inch, regexp(name, '\d+', 'match'))) % 不为空
        name_inch = inch{contains(inch, regexp(name, '\d+', 'match'))};
        fpath = fullfile(currentDir, [name_inch, '-', name_locat, '.mat']);
    else
        fpath = fullfile(currentDir, [name_locat, '.mat']);
    end

    % 创建一个临时结构体，其字段名就是 current_name，字段值是 modes
    temp_struct = struct();
    temp_struct.(name) = data;

    save(fpath, '-struct', 'temp_struct', '-v7.3');
    fprintf('\n--- Saved modes for "%s" to "%s" ---\n', name, fpath);
elseif strcmp(obj, 'STFT')
    baseDir = fullfile('..', 'Datasets', 'ProcessedCWRU', 'STFT');

    faultDir = fullfile(baseDir,  exp{1},  rpm);
    normalDir = fullfile(baseDir,  exp{2},  rpm);

    % 故障数据目录
    if ~exist(faultDir, 'dir')
        mkdir(faultDir);
        fprintf('Created fault directory: %s\n', faultDir);
    else
        fprintf('Fault directory already exists: %s\n', faultDir);
    end

    % 正常数据目录
    if ~exist(normalDir, 'dir')
        mkdir(normalDir);
        fprintf('Created normal directory: %s\n', normalDir);
    else
        fprintf('Normal directory already exists: %s\n', normalDir);
    end
    % -----------------------------------------------------------------------

    % 根据当前数据名称确定正确的写入目录
    if strcmp(name, 'Normal')
        currentDir = normalDir;
    else
        currentDir = faultDir;
    end

    % 构造输出 .mat 文件的完整路径
    name_locat = locat{contains(locat, regexprep(name, '[^a-zA-Z]', ''))};
    if any(contains(inch, regexp(name, '\d+', 'match'))) % 不为空
        name_inch = inch{contains(inch, regexp(name, '\d+', 'match'))};
        fpath = fullfile(currentDir, [name_inch, '-', name_locat, '-', num2str(idx), '.mat']);
    else
        fpath = fullfile(currentDir, [name_locat, '-', num2str(idx), '.mat']);
    end

    real_S = real(data); % 实部
    imag_S = imag(data); % 虚部

    data_struct = struct();
    data_struct.real = real_S;
    data_struct.imag = imag_S;

    save(fpath, '-struct', 'data_struct', '-v7.3');
    fprintf('\n--- Saved data for "%s" to "%s" ---\n', name, fpath);
else
    
end

end
