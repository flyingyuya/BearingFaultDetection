% Use ICEEMDAN(v2014) to perform feature extraction on CWRU dataset:
% Cite:
% [1] Marcelo A. Colominas, Gastón Schlotthauer, María E.
%       Torres,Improved complete ensemble EMD: A suitable tool for biomedical signal processing,Biomedical Signal Processing and Control,Volume 14,2014,Pages 19-29.
%       https://doi.org/10.1016/j.bspc.2014.06.009.
%
% -------------------------------------------------------------------------
% Date: Sep. 3,2025
% Authors:
% For problems with the code, please contact the authors:  
% 
% -------------------------------------------------------------------------
%  This version was run on Matlab R2021a
%--------------------------------------------------------------------------

exp = {'12DriveEndFault', 'NormalBaseline'}; % in '12DriveEndFault', '12FanEndFault', '48DriveEndFault' or 'NormalBaseline'.
rpm = '1797'; % in '1797', '1772', '1750' or '1730'.
inch = {'0.007', '0.014', '0.021'};
locat = {'Normal', 'Ball', 'InnerRace', 'OuterRace6'};

% data_struct = DataLoad(exp, rpm, inch, locat);
% data_table = struct2table(data_struct);
data_table = struct2table(DataLoad(exp, rpm, inch, locat));

Nstd = 0.2;         % noise standard deviation
NR = 200;           % number of realizations
MaxIter = 500;      % maximum number of sifting iterations allowed
SNRFlag = 1;        % signal-to-noise ratio flag

Fs = 12000;         % actual operating frequency
wlength = 512;      % window length
noverlap = 256;     % overlapping length
nfft = (256-1)*2;   % fft points, To fit the image size: 256x256

names = data_table.Properties.VariableNames;

% --- Calculate the global mean and std ---
all_data_combined = [];
for j = 1:length(names)
    all_data_combined = [all_data_combined; data_table.(names{j})(:)];
end

global_mean = mean(all_data_combined);
global_std = std(all_data_combined);
% ---------------------------------

for j = 1:length(names)
    data = data_table.(names{j})(:);

    % --- Apply global Z-score normalization ---
    if global_std > 0 % Avoid dividing by zero
        data = (data - global_mean) / global_std;
    else
        data = zeros(size(data));
    end
    % ---------------------------------
    [modes, its] = iceemdan(data, Nstd, NR, MaxIter, SNRFlag);
    DataSave(modes, names{j}, exp, rpm, inch, locat, 'ICEEMDAN');
    for k = 1:size(modes, 1)-1
        [S, F, T] = spectrogram(modes(k,:), wlength, noverlap, nfft, Fs);
        DataSave(S, names{j}, exp, rpm, inch, locat, 'STFT', k);
    end
end
% --------------------------------------------------------------------------------------
% A test example is used to debug and determine hyperparameters:

% [modes, its] = iceemdan(data_table.(1), Nstd, NR, MaxIter, SNRFlag);
% t = 1:length(data_table.(1));
% [a, b]=size(modes);
%
% figure;
% subplot(a+1, 1, 1);
% plot(t, data_table.(1)); % the oringal signal is in the first row of the subplot
% ylabel('oringal')
% set(gca, 'xtick', [])
% axis tight;
%
% for i = 2:a
%     subplot(a+1, 1, i);
%     plot(t, modes(i-1, :));
%     ylabel(['IMF ' num2str(i-1)]);
%     set(gca, 'xtick', [])
% xlim([1 length(data_table.(1))])
% end
%
% subplot(a+1, 1, a+1)
% plot(t, modes(a, :))
% ylabel(['Residue'])
% xlim([1 length(data_table.(1))])
%
% figure;
% boxplot(its);
% --------------------------------------------------------------------------------------
