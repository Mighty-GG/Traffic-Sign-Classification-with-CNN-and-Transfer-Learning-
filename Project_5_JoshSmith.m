% Name: Josh Smith
% ID: 0001033853
% Project 5
% CS 4732

trainFolder = 'archive'; %set path to training folder
metaFile = fullfile('archive', 'Train.csv'); %path to CSV metadata file

%define class ID mappings for each category
circles = [0:5, 7:10, 15, 16, 17, 20]; 
triangles = [11, 13, 18:31];
blueSigns = 33:40;
excluded = [6, 12, 14, 32, 41, 42]; %IDs to be excluded from training

data = readtable(metaFile); %read CSV data

data = data(~ismember(data.ClassId, excluded), :); %filter out rows with excluded class IDs

data.NewLabel = repmat("Unknown", height(data), 1); %add a new column for mapped labels and assign 'Unknown' by default
%assign class labels based on the ClassId
data.NewLabel(ismember(data.ClassId, circles)) = "Circle";
data.NewLabel(ismember(data.ClassId, triangles)) = "Triangle";
data.NewLabel(ismember(data.ClassId, blueSigns)) = "BlueSign";

%create output directory for categorized pictures
outputDir = "Categorized Pictures";
mkdir(outputDir);
categories = {'Circle', 'Triangle', 'blueSign'}; %define label categories

%create subfolders for each category
for i = 1:numel(categories)
    mkdir(fullfile(outputDir, categories{i}));
end

%Move each image to its corresponding category folder
for i = 1:height(data)
    src = fullfile(trainFolder, data.Path{i}); %source path to image
    [~, fileName, ext] = fileparts(data.Path{i}); %extract filename and extension
    dst = fullfile(outputDir, data.NewLabel{i}, strcat(fileName, ext)); %destination path
    copyfile(src, dst); %copy image to appropriate subfolder
end

net = alexnet; %load pretrained AlexNet 
inputSize = net.Layers(1).InputSize; %get the input size needed for CNN

%create an image datastore from the categorized images
imds = imageDatastore(outputDir,...
    "IncludeSubfolders",true, ...
    'LabelSource','foldernames');

%define valid class labels and subset only those images
validLabels = ["Circle", "Triangle", "blueSign"];
imds = subset(imds, ismember(imds.Labels, validLabels));
imds.Labels = categorical(imds.Labels, validLabels); %convert labels to categorical to standardize

[imdsTrain, imdsTest] = splitEachLabel(imds, 0.8, 'randomized'); %split data into training (80%) and testing (20%) sets

%define image augmentation operations
imageAug = imageDataAugmenter(...
    'RandXReflection',true, ...
    'RandXTranslation', [-10, 10], ...
    'RandYTranslation', [-10, 10]);

%apply augmentation to training and testing data
augimdsTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain,...
    'DataAugmentation', imageAug);
countEachLabel(imdsTrain)
augimdsTest = augmentedImageDatastore(inputSize(1:2), imdsTest);

%modify final layers of AlexNet for new classification task
layers = net.Layers;
layers(end-2) = fullyConnectedLayer(3, 'Name', 'fc8'); %set output to 3 classes 
layers(end) = classificationLayer('Name', 'output'); %define classification output

%define training hyperparameters
options = trainingOptions('sgdm', ...
    'ValidationData',augimdsTest, ...
    'ValidationFrequency', 100, ...
    'MiniBatchSize', 64, ...
    'MaxEpochs', 6, ...
    'InitialLearnRate', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false, ...
    'Plots', 'training-progress');

trainedNet = trainNetwork(augimdsTrain, layers, options); %train the network using augmented data

predictedLabels = classify(trainedNet, augimdsTest); %predict class labels for test data
trueLabels = imdsTest.Labels; %get the ground truth labels

accuracy = mean(predictedLabels == trueLabels) %calculate accuracy of the model


confusionchart(trueLabels, predictedLabels); %display the confusion chart
%create a table to summarize hyperparameters and performance
hyperparams = table(64, 6, 1e-4, accuracy,...
    'VariableNames', {'MiniBatchSize', 'Epochs', 'LearnRate', 'Accuracy'});
disp(hyperparams) %display the summary table

