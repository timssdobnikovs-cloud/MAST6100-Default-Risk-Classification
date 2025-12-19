################################################################################################################
# Final Assessment Title for (code) : Classification Modelling for predicting Default Risk                     # 
# Student: Tims Sdobnikovs                                                                                     #
# File: default_of_credit_card_clients.csv                                                                     #
#                                                                                                              #
# Description:                                                                                                 #
# This R code scrip is split into three steps first I started with some light data quality/ if needed cleaning #
# checks to ensure the Data set Criteria was met (Chapter 1 functions and summaries).                          #
# Then we move on to the Exploratory Data analysis given the size of the data set i used for a baseline        #
# 5 of the 23 variable you will notice some of the variables are quite repetitive e.g. X6-X11 are essentially  #
# the same only difference being the delay of the payments. In this section I focused exclusively on histograms#
# and box plots most of the content here is from chapter 2 including the functions used. Finally I completed   #
# main task which was to use 4 classification models to not just judge their predictive performance, but also  #
# compare the strengths and weaknesses of each method (interpretability vs flexibility), using the same        #
# train/test split throughout for fair comparison. This included content taught in lectures from chapter 1-5   #
# and 8                                                                                                        #
# Modelling strategy was as follows:                                                                           #
# 1. Baseline Logistic Regression (GLM)                                                                        #
# 2. Regularized Logistic Regression (Lasso)                                                                   #
# 3. Tree-based Classification                                                                                 #
# 4. Neural Network                                                                                            #
################################################################################################################




################################################################################################################
# REQUIREMENTS:                                                                                                #
# R version: 4.4.3 (minimum)                                                                                   #
#                                                                                                              #
# Packages used:                                                                                               #
# ggplot2   : Data visualisation (EDA)                                                                         #
# corrplot  : Correlation analysis in EDA                                                                      #
# glmnet    : Regularised logistic regression (LASSO)                                                          #
# rpart     : Classification trees                                                                             #
# rpart.plot: Tree visualisation                                                                               #
# nnet      : Feed-forward neural networks                                                                     # 
################################################################################################################




################################################################################################################
# SETUP: Install and load these packages if you haven't already:                                               #
install.packages("ggplot2")                                                                                    #  
install.packages("corrplot")                                                                                   #
install.packages("glmnet")                                                                                     #  
install.packages("rpart")                                                                                      #
install.packages("rpart.plot")                                                                                 #
install.packages("nnet")                                                                                       #
# Now Load the packages using Library function                                                                 #
library(ggplot2)                                                                                               #
library(corrplot)                                                                                              #
library(glmnet)                                                                                                #
library(rpart)                                                                                                 #
library(rpart.plot)                                                                                            #
library(nnet)                                                                                                  #
# For reproducibility                                                                                          #
set.seed(123)                                                                                                  #
################################################################################################################




################################################################################################################
# Step 1: Data quality/cleaning process and ensuring the "DataSets" Criteria in Brief has been met:            #
# 1) Source: UCI / Kaggle / OpenML (public repository)                                                         #
# 2) >=1000 observations                                                                                       #
# 3) >=10 predictor variables                                                                                  #
# 4) Suitable for classifciation                                                                               #
# 5) Not used in a "common toy dataset" or in class                                                            #
# 6) Missing data not present in >30% of observations                                                          #
################################################################################################################
default <- read.csv("default_of_credit_card_clients.csv", header = TRUE)                                         # I had to rename due to xls format but be rest assured the following checks are of the same data set and are of the same type no formatting errors

dim(default)                                                                                                     # confirms >=1000 observations here we have 30000

names(default)                                                                                                   # Confirms >=10 predictors and identifies response variable as "Y", here we have 23

str(default)                                                                                                     # Confirms variable types as numeric vs categorical for classification

colSums(is.na(default))                                                                                          # =0 and confirms missing data not present  (satisfies the "must not have >30%")

mean(complete.cases(default))                                                                                    # another missing data check we can see output of 1 (therefore 100% rows complete)




################################################################################################################
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA), Given the size (30,000) and dimensional (23 predictors) of the      #
# data set, the EDA is kept concise and focused only on a small number of logically important predictors to    #
# inform to our subsequent classification modelling.                                                           #
# with that in mind I chose to investigate Credit limit (X1 or LIMIT_BAL), Most recent repayment status        #
# (X6 or PAY_0), Most recent Bill amount (X12 or BILL_AMT1), Most payment amount (X18 or PAY_AMT1)  and Age in #
#years (X5 or AGE), I believe these to be the most relevant predictors for light EDA                           #
################################################################################################################
#Response Variable proportions:
table(default$Y)                                                                                                 # useful summary of 0's and 1's that show how many defaults vs no defaults ( some inbalance 22%)
prop.table(table(default$Y))                                                                                     # Proportions to note imbalances again (multiply by 100 for percentage % form )

#Global Overview:(to be able to use summary function we need to first remove the column descriptor rows and Id's)
default <- default[-1, ]                                                                                         # removes extra header row ( we already know what X1-X23 and Y are)

default <- default[ ,-1]                                                                                         # removes the ID column X which is just 1,2, 3,...etc

default[] <- lapply(default, function(x) as.numeric(x))                                                          # Now just convert columns to numeric now that the text row is gone 

summary(default)                                                                                                 # Numeric summaries to visualize quantiles including min/max functions

                                                                                                                 # Function for clarity and visualization. Just removes R Studio's Science penalty making the numbers full visual value visible
# Credit limit vs Y (default Status 0,1)

options(scipen = 999)
boxplot(X1 ~ Y, data =default,
        main = "Credit Limit vs Default Outcome",
        xlab = "Y(0 = No Default, 1 = Default)",
        ylab = "Credit Limit")                                                                                   # Box plot for Credit Limit vs response variable Y                                                                            

# Most Recent Payment Status vs default status
table(default$X6, default$Y)
prop.table(table(default$X6, default$Y), 2)

boxplot(X6 ~ Y, data =default,
        main = "Most Recent Repayment Status vs Default Outcome",
        xlab = "Y(0 = No Default, 1 = Default)",
        ylab = "Repayment Status")                                                                               # Box plot for Credit Limit vs response variable Y                                                                            

# Bill amount vs default
boxplot(X12 ~ Y, data = default,
        main = "Most Recent Bill Amount vs Default Outcome",
        xlab = "Y (0 = No Default, 1 = Default)",
        ylab = "Bill Amount")                                                                                    # Box plot for most recent bill amount vs Default Outcome

# Payment amount vs default
boxplot(log1p(X18) ~ Y, data = default,
        main = "Log(Payment Amount + 1) vs Default Outcome",
        xlab = "Y (0 = No Default, 1 = Default)",
        ylab = "log(Payment Amount + 1)")                                                                        # Box plot for Payment amount vs Default Outcome (logged for better visualisation)

# Age vs Default Outcome
boxplot(X5 ~ Y, data =default,
        main = "Age vs Default Outcome",
        xlab = "Y(0 = No Default, 1 = Default)",
        ylab = "Age")                                                                                            # Box Plot for Age vs Default Outcome

# Simple grouped summaries for each of the investigated variables (Credit Limit, Most recent Repayment Status,
# Age in years Respectively)
tapply(default$X1, default$Y, summary)
tapply(default$X6, default$Y, summary)
tapply(default$X12, default$Y, summary)   
tapply(default$X18, default$Y, summary)  
tapply(default$X5, default$Y, summary)
#ggplot equivalent for better visualization of the frequencies using colored histograms these three specific 


# Credit limit
ggplot(default, aes(x = X1)) +
  geom_histogram(bins = 30, fill = "blue", color = "black") +
  labs(title = "Distribution of Credit Limit",
       x = "Credit Limit",
       y = "Count") +
  theme_minimal()                                                                                                # histogram showing distribution of credit limits

# Repayment status

ggplot(default, aes(x = X6)) +
  geom_histogram(binwidth = 1, fill = "green", color = "black") +
  labs(title = "Distribution of Most Recent Repayment Status",
       x = "Repayment Status (X6)",
       y = "Count") +
  theme_minimal()                                                                                                # frequency of the discrete repayment status values

# Bill amount (most recent)
ggplot(default, aes(x = X12)) +
  geom_histogram(bins = 30, fill = "purple", color = "black") +   
  labs(title = "Distribution of Most Recent Bill Amount",
       x = "Bill Amount (NT Dollars)",
       y = "Count") +
  theme_minimal()                                                                                                # Frequency of Bill amounts

# Payment amount (most recent)
ggplot(default, aes(x = X18)) +
  geom_histogram(bins = 30, fill = "orange", color = "black") +   
  labs(title = "Distribution of Most Recent Payment Amount",
       x = "Payment Amount (NT Dollars)",
       y = "Count") +
  theme_minimal()                                                                                                # Payment amount distribution frequency
# Age

ggplot(default, aes(x = X5)) +
  geom_histogram(bins = 30, fill = "red", color = "black") +
  labs(title = "Distribution of Age",
       x = "Age (years)",
       y = "Count") +
  theme_minimal()                                                                                                # age distribution across all clients 

#Correlation Heatmap for these three Variables

vars <- default[, c("X1", "X6","X12","X18", "X5")]                                                               # subset of variables used in the EDA

cor_matrix <- cor(vars)                                                                                          # computes the pearson correlation matrix

corrplot::corrplot(cor_matrix,
                   method = "color",
                   addCoef.col = "black",
                   tl.col = "black",
                   number.cex = 0.8)                                                                             # visual correlation summary between selected predictors for the three variables 




################################################################################################################
# Step 3: Classification Modelling:                                                                            #
#                                                                                                              #
# Here we will be building on the EDA by comparing and fitting multiple classification models for predicting   #
# credit card default. Models will be in increasing order of complexity GLM--> regularized regression -->      #
# tree based methods --> and a neural network. As Discussed in Intro                                           #
################################################################################################################
# Train/test split  setup:
set.seed(123)                                                                                                    # for reproducibility criterion

default$Y_factor <- factor(default$Y, levels = c(0,1))                                                           # for certain classifiers

n <- nrow(default)

train_index <- sample(1:n, size = 0.7 * n)                                                                       # Actual train/test split setup (70/30) based on sample() and 70%*n

train <- default[train_index, ]                                                                                  # train split

test <- default[-train_index, ]                                                                                  # test split

table(train$Y_factor)                                                                                            # verification check using table()

prop.table(table(train$Y_factor))                                                                                # double checking the proportions




################################################################################################################
# Model 1: Baseline Logistic regression 5 predictor variable fit for comparison                                #
################################################################################################################
glm_baseline <- glm(Y ~ X1 + X6 + X12 + X18 + X5, data = train, family = binomial)                               # Fits a logistic regression model using small subset of predictors using binomial family and binary classification

summary(glm_baseline)                                                                                            # summary of results for each covariate including the intercept

glm_prob <- predict(glm_baseline, newdata = test, type = "response")                                             # generating the predicted probabilities based upon the test dataset

glm_pred <- ifelse(glm_prob >=0.5, 1, 0)                                                                         # using a 0.5 threshold i'm converting the probabilities into simple class predictions here

table(Predicted = glm_pred, Actual = test$Y)                                                                     # This is the confusion matrix we got taught in class comparing predicted vs actual outcomes

mean(glm_pred == test$Y)                                                                                         # this is our most important function to find the classifications accuracy 




################################################################################################################
# Model 2: LASSO logistic regression with all predictor variables being tested                                 #
################################################################################################################
#Make sure our Response variable Y is numeric (already done in step 1 but just for verification)
train$Y <- as.numeric(train$Y)                                                                                   # Ensuring the response is numeric (glmnet requirement)

test$Y <- as.numeric(test$Y)                                                                                     # Same conversion applied to the test set 

#build out X (design) matrix which expands the factors into dummy variables:
x_train <- model.matrix(~ . - Y - Y_factor, data = train)[, -1]                                                  # drops the intercept column we already seen this in the baseline

y_train <- train$Y                                                                                               # Response Vector for training data

x_test <-model.matrix(~ . - Y - Y_factor, data = test)[, -1]                                                     # Now repeating for test data this is the design matrix

y_test <- test$Y                                                                                                 # Response vector for test data

# Fit our LASSO model with cross-validation (alpha =1)
set.seed(123)                                                                                                    # for consistency with our split seed

lasso_cv <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 1)                                          # fitting the LASSO model using cross-validation alpha = 1 just specifies the L1 penalty for LASSO

#predict the probabilities on test set
lasso_prob <- as.numeric(predict(lasso_cv, newx = x_test, s = "lambda.min", type = "response"))                  # using the fitted lasso model and with a test predictor matrix we are predicting the probabilities SPECIFIC to the test set using a lambda that minimizes CV error

#now we need our class predictions
lasso_pred <- ifelse(lasso_prob >= 0.5, 1, 0)                                                                    # Converting the probabilities to class labels

#Evaluation using table() and mean()
table(Predicted = lasso_pred, Actual = y_test)                                                                   # Confusion Matrix for LASSO predictions

mean(lasso_pred == y_test)                                                                                       # Our check for classifications models accuracy

#Now to check which predictors LASSO kept that weren't zero coefficient:
coef_lasso <- coef(lasso_cv, s = "lambda.min")                                                                   # Extracts LASSO coefficients at optimal lambda

coef_lasso[coef_lasso[,1] != 0, , drop = FALSE]                                                                  # This is a really useful tool to display the predictors with non-zero coefficients it also shows us which covariate is most significant (X6 but more on report later)

sort(abs(coef_lasso[,1]), decreasing = TRUE)[1:6]                                                                # I'm just sorting them here from most significant to least significant (Identifying the most influential predictors)




################################################################################################################
# Model 3: Classification Tree                                                                                 #
################################################################################################################
tree_model <- rpart(Y_factor ~ . - Y, data = train, method = "class", control = rpart.control(cp = 0.01))        # using factor response for clarification  and simple pruning to avoid any over fitting that may occur

rpart.plot(tree_model, type=2, extra = 104)                                                                      # visualizing the three using r part plot

#Predicting class probabilities similar to before
tree_prob <- predict(tree_model, newdata = test, type = "prob")[,2]                                              # Specific to the probabilities of "class 1"

#converting to class labels
tree_pred <- ifelse(tree_prob >=0.5, 1, 0)                                                                       # Converting the probabilities to class labels once again and using threshold of 0.5

#Evaluation to determine accuracy again ]
table(predicted = tree_pred, Actual = test$Y)                                                                    # Confusion matrix for tree predictions
 
mean(tree_pred == test$Y)                                                                                        # Classification accuracy for tree model




################################################################################################################
# Model 4: Neural Network (most complex but also most flexible in terms of parameters)                         #
################################################################################################################
#Data prep we need to remove the response variables
x_train_nn <- subset(train, select = -c(Y, Y_factor))                                                            # Removing the response variables from the training predictors 

x_test_nn <- subset(test, select = -c(Y, Y_factor))                                                              # Removing the response variables from the test predictors

#now to standardize using our training data stats
x_train_nn_scaled <- scale(x_train_nn)                                                                           # Standardizing the training predictor with mean=0 and standard deviation =1

x_test_nn_scaled <- scale(x_test_nn,
                          center = attr(x_train_nn_scaled, "scaled:center"),
                          scale = attr(x_train_nn_scaled, "scaled:scale"))

# now including our response variable:
y_train_nn <- train$Y                                                                                            # Training response variable

y_test_nn <- test$Y                                                                                              # Testing response variable

#Fitting the neural network (1 hidden layer and 5 hidden units)

nn_model <- nnet(
  x=x_train_nn_scaled,                                                                                           # Fitting the actual neural network here  using scaled training predictors
  y=y_train_nn,                                                                                                  # the training responses
  size = 5,                                                                                                      # Number of hidden units
  linout = FALSE,                                                                                                # our output for the logistic classification
  maxit = 200,                                                                                                   # number of iterations(training)
  decay = 0.01)                                                                                                  # We want to reduce our over fitting so we need to introduce a weight decay here

#predicting the probabilities
nn_prob <- predict(nn_model, x_test_nn_scaled, type = "raw")                                                     # Predicting the probabilities on the test set

nn_pred <- ifelse(nn_prob >=0.5, 1, 0)                                                                           # converting the probabilities to class labels again with same threshold as before

#Evaluation
table(Predicted = nn_pred, Actual = y_test_nn)                                                                   # Confusion Matrix for the neural networks predictions

mean(nn_pred == y_test_nn)                                                                                       # Classification accuracy for the neural network




################################################################################################################
# CONCLUSION:                                                                                                  #
# In conclusion we have developed a script that implements a structure classification approach using the four  #
# specified models with increasing complexity. All of the models have been trained using the same 70/30 % train#
# test split to ensure safe comparison. I have assessed the quality of these models in relation to the data set#
# primarily through the use of confusion matrices and classification accuracy.                                 #
#                                                                                                              #
# for quick analysis before the actual report the baseline logistic regression provided a strong interpretable #
# benchmark with high accuracy, The lasso Model addressed potential multicollinearity and any separation issues#
# by applying regularization. The tree based model and neural networks were added specifically to capture      #
# non-linear relationships and provide as judged by the accuracy and interpetability of the models  flexible   #
# alternatives to linear models.                                                                               #
#                                                                                                              #
#                                                                                                              #
# For a more detailed interpretation of model performance, strengths and any limitations please refer to the   #
# accompanying report in the gitHub link.                                                                      #
################################################################################################################







