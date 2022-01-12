import numpy as np
from collections import Counter
import time


# np.set_printoptions(suppress=True)


class DecisionNode:
    """Class to represent a single node in a decision tree."""

    def __init__(self, left, right, decision_function, class_label=None):
        """Create a decision function to select between left and right nodes.
        Note: In this representation 'True' values for a decision take us to
        the left. This is arbitrary but is important for this assignment.
        Args:
            left (DecisionNode): left child node.
            right (DecisionNode): right child node.
            decision_function (func): function to decide left or right node.
            class_label (int): label for leaf node. Default is None.
        """

        self.left = left
        self.right = right
        self.decision_function = decision_function
        self.class_label = class_label

    def decide(self, feature):
        """Get a child node based on the decision function.
        Args:
            feature (list(int)): vector for feature.
        Return:
            Class label if a leaf node, otherwise a child node.
        """

        if self.class_label is not None:
            return self.class_label

        elif self.decision_function(feature):
            return self.left.decide(feature)

        else:
            return self.right.decide(feature)


def load_csv(data_file_path, class_index=-1):
    """Load csv data in a numpy array.
    Args:
        data_file_path (str): path to data file.
        class_index (int): slice output by index.
    Returns:
        features, classes as numpy arrays if class_index is specified,
            otherwise all as nump array.
    """

    handle = open(data_file_path, 'r')
    contents = handle.read()
    handle.close()
    rows = contents.split('\n')
    out = np.array([[float(i) for i in r.split(',')] for r in rows if r])

    if (class_index == -1):
        classes = out[:, class_index]
        features = out[:, :class_index]
        return features, classes
    elif (class_index == 0):
        classes = out[:, class_index]
        features = out[:, 1:]
        return features, classes

    else:
        return out


def build_decision_tree():
    """Create a decision tree capable of handling the sample data.
    Tree is built fully starting from the root.
    Returns:
        The root node of the decision tree.
    """
    final_decision_node_true = DecisionNode(None, None, None, 1)
    final_decision_node_false = DecisionNode(None, None, None, 0)

    # Nodes
    decision_tree_root = DecisionNode(None, None, lambda a: a[0] == 1)
    decision_tree_node_a3 = DecisionNode(None, None, lambda a: a[2] == 1)
    decision_tree_node_a4_1 = DecisionNode(None, None, lambda a: a[3] == 1)
    decision_tree_node_a4_2 = DecisionNode(None, None, lambda a: a[3] == 0)

    decision_tree_node_a4_1.left = final_decision_node_true
    decision_tree_node_a4_1.right = final_decision_node_false

    decision_tree_node_a4_2.left = final_decision_node_true
    decision_tree_node_a4_2.right = final_decision_node_false

    decision_tree_node_a3.left = decision_tree_node_a4_1
    decision_tree_node_a3.right = decision_tree_node_a4_2

    decision_tree_root.left = DecisionNode(None, None, None, 1)
    decision_tree_root.right = decision_tree_node_a3

    return decision_tree_root


def confusion_matrix(classifier_output, true_labels):
    """Create a confusion matrix to measure classifier performance.
    Output will in the format:
        [[true_positive, false_negative],
         [false_positive, true_negative]]
    Args:
        classifier_output (list(int)): output from classifier.
        true_labels: (list(int): correct classified labels.
    Returns:
        A two dimensional array representing the confusion matrix.
    """

    classifier_output = np.array(classifier_output)
    true_labels = np.array(true_labels)

    result = np.logical_and(classifier_output, true_labels)

    true_positive = np.count_nonzero(result)
    # print(result, "tp", true_positive)

    result1 = np.logical_or(classifier_output, true_labels)
    true_negative = np.count_nonzero(result1 == 0)

    count_1 = np.count_nonzero(true_labels)
    count_0 = np.count_nonzero(true_labels == 0)
    new_list = [[true_positive, count_1 - true_positive],
                [count_0 - true_negative, true_negative]]

    # print(new_list)

    return new_list


def precision(classifier_output, true_labels):
    """Get the precision of a classifier compared to the correct values.
    Precision is measured as:
        true_positive/ (true_positive + false_positive)
    Args:
        classifier_output (list(int)): output from classifier.
        true_labels: (list(int): correct classified labels.
    Returns:
        The precision of the classifier output.
    """

    result = confusion_matrix(classifier_output, true_labels)
    # print(result)

    val = result[0][0] / (result[0][0] + result[1][0])
    return val


def recall(classifier_output, true_labels):
    """Get the recall of a classifier compared to the correct values.
    Recall is measured as:
        true_positive/ (true_positive + false_negative)
         [[true_positive, false_negative],
         [false_positive, true_negative]]
    Args:
        classifier_output (list(int)): output from classifier.
        true_labels: (list(int): correct classified labels.
    Returns:
        The recall of the classifier output.
    """

    result = confusion_matrix(classifier_output, true_labels)
    # print(result)

    val = result[0][0] / (result[0][0] + result[0][1])
    return val


def accuracy(classifier_output, true_labels):
    """Get the accuracy of a classifier compared to the correct values.
    Accuracy is measured as:
        correct_classifications / total_number_examples
    Args:
        classifier_output (list(int)): output from classifier.
        true_labels: (list(int): correct classified labels.
    Returns:
        The accuracy of the classifier output.
    """

    result = confusion_matrix(classifier_output, true_labels)

    return (result[0][0] + result[1][1]) / len(true_labels)


def gini_impurity(class_vector):
    """Compute the gini impurity for a list of classes.
    This is a measure of how often a randomly chosen element
    drawn from the class_vector would be incorrectly labeled
    if it was randomly labeled according to the distribution
    of the labels in the class_vector.
    It reaches its minimum at zero when all elements of class_vector
    belong to the same class.
    Args:
        class_vector (list(int)): Vector of classes given as 0 or 1.
    Returns:
        Floating point number representing the gini impurity.
    """
    total_count = len(class_vector)
    if total_count == 0:
        return 0

    class_vector = np.array(class_vector)
    # print(class_vector)
    count1 = np.count_nonzero(class_vector)
    count0 = np.count_nonzero(class_vector == 0)

    p1 = (count1 / total_count) * (count1 / total_count)
    p0 = (count0 / total_count) * (count0 / total_count)

    return 1 - (p1 + p0)


def gini_gain(previous_classes, current_classes):
    """Compute the gini impurity gain between the previous and current classes.
    Args:
        previous_classes (list(int)): Vector of classes given as 0 or 1.
        current_classes (list(list(int): A list of lists where each list has
            0 and 1 values).
    Returns:
        Floating point number representing the information gain.
    """
    dataset_impurity = gini_impurity(previous_classes)
    # print("Data set impurity: ", dataset_impurity)

    sum_impurity = 0
    for each_class in current_classes:
        sum_impurity = sum_impurity + (len(each_class) / len(previous_classes)) * gini_impurity(each_class)
        # print(sum_impurity)

    impurity_removed = dataset_impurity - sum_impurity

    # print("Impurity removed: ", impurity_removed)
    return impurity_removed


def calculate_probability_density(x, mean, variance):
    if variance == 0:
        variance = 0.0001
    denom = (2 * 3.14 * variance) ** .5
    num = 2.718281828 ** (-(float(x) - float(mean)) ** 2 / (2 * variance))
    return num / denom




def calculate_split(x, feature, classes):
    # Split into 0's and 1's
    index_0 = np.where(classes == 0)
    index_1 = np.where(classes == 1)

    vals_0 = np.array(feature)[index_0]
    vals_1 = np.array(feature)[index_1]

    mean_0 = np.array(vals_0).mean()
    variance_0 = np.array(vals_0).var()
    mean_1 = np.array(vals_1).mean()
    variance_1 = np.array(vals_1).var()

    p_0 = calculate_probability_density(x, mean_0, variance_0)
    p_1 = calculate_probability_density(x, mean_1, variance_1)
    if p_0 >= p_1:
        return 0
    else:
        return 1


def calculate_probability_density_feature(feature, classes):
    # Split into 0's and 1's
    index_0 = np.where(classes == 0)
    index_1 = np.where(classes == 1)

    vals_0 = np.array(feature)[index_0]
    vals_1 = np.array(feature)[index_1]

    mean_0 = np.array(vals_0).mean()
    variance_0 = np.array(vals_0).var()
    sd_0 = variance_0 ** (1 / 2)
    mean_1 = np.array(vals_1).mean()
    variance_1 = np.array(vals_1).var()
    sd_1 = variance_1 ** (1 / 2)
    result = []
    for index, each_value in enumerate(feature):
        p_0 = calculate_probability_density(each_value, mean_0, variance_0)
        p_1 = calculate_probability_density(each_value, mean_1, variance_1)
        # print(p_0, p_1, each_value, classes[index])
        if p_0 >= p_1:
            result.append(0)
            # print("Chose : 0")
        else:
            result.append(1)
            # print("Chose : 1")

    return result


def get_decision_boundary(feature, classes):
    # Split into 0's and 1's
    index_0 = np.where(classes == 0)
    index_1 = np.where(classes == 1)

    vals_0 = np.array(feature)[index_0]
    vals_1 = np.array(feature)[index_1]

    mean_0 = np.array(vals_0).mean()
    variance_0 = np.array(vals_0).var()
    sd_0 = variance_0 ** (1 / 2)
    mean_1 = np.array(vals_1).mean()
    variance_1 = np.array(vals_1).var()
    sd_1 = variance_1 ** (1 / 2)
    result = []
    for each_value in feature:
        p_0 = calculate_probability_density(each_value, mean_0, variance_0)
        p_1 = calculate_probability_density(each_value, mean_1, variance_1)
        if p_0 > p_1:
            print(p_0, p_1)
            result.append(0)
        else:
            result.append(1)

    #     Calculate boundaries
    # x = 1/(2*sd_0**2) - 1/(2*sd_1**2)
    # y = mean_1/(sd_1**2) - mean_0/(sd_0**2)
    # z = mean_0**2 /(2*sd_0**2) - mean_1**2 / (2*sd_1**2) - np.log(sd_1/sd_0)
    #
    # intersecting_points  =  np.roots([x,y,z])
    # print(intersecting_points)
    #
    # result = []
    # for each_point in intersecting_points:
    #     print(min(feature), max(feature))
    #     if min(feature) <= each_point <= max(feature):
    #         result.append(each_point)

    return result


def calculate_gini_gain_split(each_feature, classes):
    feature_set = np.array(list(each_feature))
    # classify_set = (feature_set < split_val).astype(int)
    classify_set = calculate_probability_density_feature(each_feature, classes)
    test_result = confusion_matrix(classify_set, classes)
    # print(test_result[0][0] + test_result[1][1], test_result[0][1] + test_result[1][0])

    #      calculate gini gain
    current_class1 = list(np.ones(test_result[0][0])) + list(np.zeros(test_result[0][1]))
    current_class2 = list(np.zeros(test_result[1][1])) + list(np.ones(test_result[1][0]))
    current_classes = [current_class1, current_class2]

    gain = gini_gain(classes, current_classes)
    return gain, classify_set



def calculate_gini_gain_split_v2(each_feature, classes):
    feature_set = np.array(list(each_feature))
    mean_feature = np.mean(each_feature)
    classify_set = (feature_set >= mean_feature).astype(int)
    index_0 = np.where(classify_set == 0)
    index_1 = np.where(classify_set == 1)
    classes_l = np.array(classes)[index_1]
    classes_r = np.array(classes)[index_0]
    current_classes = [classes_l, classes_r]
    gain = gini_gain(classes, current_classes)

    return gain, classify_set, mean_feature


def get_best_alpha(features, classes):
    # Loop through features
    # Identify split based on decision boundaries
    # calculate gini gain for the feature based on identified split
    # compare gini gains of all features and then return the one with high gain value
    feature_gains = []
    gain_set = {}
    for index, each_feature in enumerate(features):
        gain, classify_set = calculate_gini_gain_split(list(each_feature), classes)
        feature_gains.append(gain)
        gain_set[index] = classify_set

    # print("Gini Gain values for features:", feature_gains)
    best_gini_gain_attribute = feature_gains.index(max(feature_gains))
    return best_gini_gain_attribute, gain_set[best_gini_gain_attribute]


def get_best_alpha_v2(features, classes):
    # Loop through features
    # Identify split based on decision boundaries
    # calculate gini gain for the feature based on identified split
    # compare gini gains of all features and then return the one with high gain value
    feature_gains = []
    split = []
    gain_set = {}
    for index, each_feature in enumerate(features):
        gain, classify_set, best_split  = calculate_gini_gain_split_v2(list(each_feature), classes)
        feature_gains.append(gain)
        gain_set[index] = classify_set
        split.append(best_split)

    # print("Gini Gain values for features:", feature_gains)
    best_gini_gain_attribute = feature_gains.index(max(feature_gains))
    return best_gini_gain_attribute, gain_set[best_gini_gain_attribute], split[best_gini_gain_attribute]


class DecisionTree:
    """Class for automatic tree-building and classification."""

    def __init__(self, depth_limit=float('inf')):
        """Create a decision tree with a set depth limit.
        Starts with an empty root.
        Args:
            depth_limit (float): The maximum depth to build the tree.
        """

        self.root = None
        self.depth_limit = depth_limit
        self.attribute_indices = []

    def fit(self, features, classes):
        """Build the tree from root using __build_tree__().
        Args:
            features (m x n): m examples with n features.
            classes (m x 1): Array of Classes.
        """

        self.root = self.__build_tree__(features, classes)

    def __build_tree__(self, features, classes, depth=0):
        """Build tree that automatically finds the decision functions.
        Args:
            features (m x n): m examples with n features.
            classes (m x 1): Array of Classes.
            depth (int): depth to build tree to.
        Returns:
            Root node of decision tree.
        """

        # print(len(features), features)
        # print(len(classes), classes)
        #     Calculate impurity of the set

        # If all elements of a list are of the same class, return a leaf node with the appropriate class label.
        dataset_impurity = gini_impurity(classes)
        current_depth = 0
        # print(dataset_impurity)
        if dataset_impurity == 0:
            return DecisionNode(None, None, None, classes[0])

        if depth <= self.depth_limit:
            feature_set = list(zip(*features))
            # print(len(feature_set), feature_set)

            best_alpha_index, split_set, split_value = get_best_alpha_v2(feature_set, classes)
            # feature_set = list(map(list, feature_set))

            # print("feature_set", feature_set)
            # print("features", features)

            decision_node = DecisionNode(None, None, lambda features:  features[best_alpha_index] >= split_value)
            #     Split the data
            # print("Best alpha", best_alpha_index)
            # print("features[best_alpha]", features[best_alpha_index])
            # print("feature_set[best_alpha]", feature_set[best_alpha_index])

            # result_data = calculate_probability_density_feature(feature_set[best_alpha_index], classes)
            split_set = np.array(split_set)
            index_0 = np.where(split_set == 0)
            index_1 = np.where(split_set == 1)

            sub_features_l = np.array(features)[index_1]
            sub_classes_l = np.array(classes)[index_1]
            sub_features_r = np.array(features)[index_0]
            sub_classes_r = np.array(classes)[index_0]

            # print("sub_classes_l: ",len(sub_classes_l), sub_classes_l)
            # print("sub_features_l: ", len(sub_features_l), sub_features_l)
            # print("sub_classes_r: ", len(sub_classes_r), sub_classes_r)
            # print("sub_features_r: ", len(sub_features_r), sub_features_r)

            if len(sub_classes_l) > 0 and len(sub_classes_r) > 0:
                decision_node.left = self.__build_tree__(sub_features_l, sub_classes_l, depth + 1)
                decision_node.right = self.__build_tree__(sub_features_r, sub_classes_r, depth + 1)
            else:
                repeated_count = Counter(classes)
                max_repeated_value = repeated_count.most_common(1)[0][0]
                # print("max_repeated_value: ", max_repeated_value)
                decision_node.left = None
                decision_node.right = None
                decision_node.decision_function = None
                decision_node.class_label = max_repeated_value
                return decision_node
            #
            # if len(sub_classes_r) > 0:
            #     decision_node.right = self.__build_tree__(sub_features_r, sub_classes_r, depth + 1)
            # else:
            #     repeated_count = Counter(classes)
            #     max_repeated_value = repeated_count.most_common(1)[0][0]
            #     # print("max_repeated_value: ", max_repeated_value)
            #     decision_node.left = None
            #     decision_node.right = None
            #     decision_node.decision_function = None
            #     decision_node.class_label = max_repeated_value
            #
            #     return decision_node


            # if len(sub_classes_r) > 0:
            #     decision_node.right = self.__build_tree__(sub_features_r, sub_classes_r, depth + 1)
            # else:
            #     repeated_count = Counter(classes)
            #     max_repeated_value = repeated_count.most_common(1)[0][0]
            #     # print("max_repeated_value: ", max_repeated_value)
            #     return DecisionNode(None, None, None, max_repeated_value)

        else:
            # print("max depth reached")
            # if a max depth is reached return the most common class as class label
            repeated_count = Counter(classes)
            max_repeated_value = repeated_count.most_common(1)[0][0]
            # print("max_repeated_value: ", max_repeated_value)
            return DecisionNode(None, None, None, max_repeated_value)

        return decision_node

    def classify(self, features):
        """Use the fitted tree to classify a list of example features.
        Args:
            features (m x n): m examples with n features.
        Return:
            A list of class labels.
        """

        class_labels = []
        # print("Root node: ", self.root)

        class_labels = [self.root.decide(each_input) for each_input in features]
        # print("class_labels: ", class_labels)

        return class_labels


def generate_k_folds(dataset, k):
    """Split dataset into folds.
    Randomly split data into k equal subsets.
    Fold is a tuple (training_set, test_set).
    Set is a tuple (features, classes).
    Args:
        dataset: dataset to be split.
        k (int): number of subsections to create.
    Returns:
        List of folds.
        => Each fold is a tuple of sets.
        => Each Set is a tuple of numpy arrays.
    """

    features_to_split = np.array(dataset[0])
    classes_to_split = np.array(dataset[1])

    num_of_elements_per_fold = int(len(classes_to_split) / k)

    folds_list = []
    element_index = []
    for i in range(k):
        element_indices = sorted(np.random.choice(len(features_to_split), num_of_elements_per_fold, replace=False))
        element_index.append(element_indices)
        features_result = features_to_split[element_indices]
        classes_result = classes_to_split[element_indices]
        folds_list.append((np.array(features_result), np.array(classes_result)))
        features_to_split = np.delete(features_to_split, element_indices, 0)
        classes_to_split = np.delete(classes_to_split, element_indices, 0)

    # print("folds: ", folds_list)
    features = np.array(dataset[0])
    classes = np.array(dataset[1])
    result_set = []

    for j in range(k):
        sub_features = np.delete(features, element_index[j], 0)
        sub_classes = np.delete(classes, element_index[j], 0)
        training_set = (sub_features, sub_classes)
        test_set = folds_list[j]
        result_set.append([training_set, test_set])

    return result_set

class RandomForest:
    """Random forest classification."""

    def __init__(self, num_trees, depth_limit, example_subsample_rate,
                 attr_subsample_rate):
        """Create a random forest.
         Args:
             num_trees (int): fixed number of trees.
             depth_limit (int): max depth limit of tree.
             example_subsample_rate (float): percentage of example samples.
             attr_subsample_rate (float): percentage of attribute samples.
        """

        self.trees = []
        self.num_trees = num_trees
        self.depth_limit = depth_limit
        self.example_subsample_rate = example_subsample_rate
        self.attr_subsample_rate = attr_subsample_rate
        self.attribute_indices = []

    def fit(self, features, classes):
        """Build a random forest of decision trees using Bootstrap Aggregation.
            features (m x n): m examples with n features.
            classes (m x 1): Array of Classes.
        """

        #     Build the tree
        #     Subsample the examples provided us (with replacement) in accordance with a provided example subsampling rate.
        number_of_samples_to_sample = int(len(classes) * self.example_subsample_rate)
        number_of_attributes_to_sample = int(len(features[0]) * self.attr_subsample_rate)

        # print("number_of_samples_to_sample: ", number_of_samples_to_sample)
        # print("number_of_attributes_to_sample", number_of_attributes_to_sample)

        #     To test, we will be using a forest with 5 trees, with a depth limit of 5, example subsample rate of 0.5 and attribute subsample rate of 0.5

        for each_tree in range(self.num_trees):
            # Create a list of sub samples from given dataset
            sub_sample_indices = sorted(np.random.choice(len(features), number_of_samples_to_sample, replace=True))
            sub_sample_features = features[sub_sample_indices]
            sub_sample_classes = classes[sub_sample_indices]
            # choose attributes at random to learn on (in accordance with a provided attribute subsampling rate). (Without replacement)
            sub_attribute_indices = sorted(np.random.choice(len(features[0]), number_of_attributes_to_sample, replace=False))
            sub_sample_features = [np.array(sub_list)[sub_attribute_indices] for sub_list in sub_sample_features]

            dt = DecisionTree()
            dt.depth_limit = self.depth_limit
            self.attribute_indices.append(sub_attribute_indices)
            self.trees.append(dt.__build_tree__(sub_sample_features, sub_sample_classes))

    def classify(self, features):
        """Classify a list of features based on the trained random forest.
        Args:
            features (m x n): m examples with n features.
        """
        class_result = []
        for index, each_tree in enumerate(self.trees):
            if each_tree is not None:
                # sub_features = [np.array(sub_list)[self.indices[index]] for sub_list in features]
                class_labels = [each_tree.decide(each_input) for each_input in features]
                class_result.append(class_labels)

        result = list(zip(*class_result))
        # print(result)
        final_res = [Counter(each_list).most_common()[0][0] for each_list in result]
        # print(class_result)
        # print(final_res)
        return final_res

class ChallengeClassifier:
    """Challenge Classifier used on Challenge Training Data."""

    def __init__(self):
        """Create challenge classifier.
        Initialize whatever parameters you may need here.
        This method will be called without parameters, therefore provide
        defaults.
        """
        # self.dataset = load_csv('challenge_train.csv', 0)
        # self.train_features, self.train_classes = self.dataset
        self.trees = []
        self.indices = []

    def fit(self, features, classes):
        """Build the underlying tree(s).
            Fit your model to the provided features.
        Args:
            features (m x n): m examples with n features.
            classes (m x 1): Array of Classes.
        """

        # forest = RandomForestv2(10, 10, 0.5, 0.2)
        # forest = RandomForestv2(7, 20, 0.9, 0.2)
        # accuracy:  0.7932489451476793 Training: 0.7355335652065355,
        # forest = RandomForestv2(15, 20, 0.9, 0.2)
        # accuracy:  0.754822182037372
        # forest = RandomForestv2(10, 20, 0.9, 0.2)
        # accuracy: 0.7385473176612417
        # forest = RandomForestv2(8, 15, 0.9, 0.2)
        # accuracy:  0.7279987944544907
        # [7, 15, 1, 0.2]
        forest = RandomForest(10, 10, 0.75, 0.75)

        forest.fit(features, classes)
        self.trees = forest.trees
        self.indices = forest.attribute_indices

    def classify(self, features):
        """Classify a list of features.
        Classify each feature in features as either 0 or 1.
        Args:
            features (m x n): m examples with n features.
        Returns:
            A list of class labels.
        """

        class_result = []
        for index, each_tree in enumerate(self.trees):
            if each_tree is not None:
                # sub_features = features[self.indices[index]]
                sub_features = [np.array(sub_list)[self.indices[index]] for sub_list in features]
                class_labels = [each_tree.decide(each_input) for each_input in sub_features]
                class_result.append(class_labels)

        result = list(zip(*class_result))
        # print(result)
        final_res = [Counter(each_list).most_common()[0][0] for each_list in result]
        # print(class_result)
        # print(final_res)
        return final_res


class Vectorization:
    """Vectorization preparation for Assignment 5."""

    def __init__(self):
        pass

    def non_vectorized_loops(self, data):
        """Element wise array arithmetic with loops.
        This function takes one matrix, multiplies by itself and then adds to
        itself.
        Args:
            data: data to be added to array.
        Returns:
            Numpy array of data.
        """

        non_vectorized = np.zeros(data.shape)
        for row in range(data.shape[0]):
            for col in range(data.shape[1]):
                non_vectorized[row][col] = (data[row][col] * data[row][col] +
                                            data[row][col])
        return non_vectorized

    def vectorized_loops(self, data):
        """Element wise array arithmetic using vectorization.
        This function takes one matrix, multiplies by itself and then adds to
        itself.
        Args:
            data: data to be sliced and summed.
        Returns:
            Numpy array of data.
        """
        # result = np.add(np.multiply(data, data), data)

        return np.add(np.multiply(data, data), data)

    def non_vectorized_slice(self, data):
        """Find row with max sum using loops.
        This function searches through the first 100 rows, looking for the row
        with the max sum. (ie, add all the values in that row together).
        Args:
            data: data to be added to array.
        Returns:
            Tuple (Max row sum, index of row with max sum)
        """

        max_sum = 0
        max_sum_index = 0
        for row in range(100):
            temp_sum = 0
            for col in range(data.shape[1]):
                temp_sum += data[row][col]

            if temp_sum > max_sum:
                max_sum = temp_sum
                max_sum_index = row

        return max_sum, max_sum_index

    def vectorized_slice(self, data):
        """Find row with max sum using vectorization.
        This function searches through the first 100 rows, looking for the row
        with the max sum. (ie, add all the values in that row together).
        Args:
            data: data to be sliced and summed.
        Returns:
            Tuple (Max row sum, index of row with max sum)
        """

        index = np.argmax(np.sum(data[0: 100, :], axis=1), axis=0)

        # print(x[index], index)
        return np.sum(data[index]), index

    def non_vectorized_flatten(self, data):
        """Display occurrences of positive numbers using loops.
         Flattens down data into a 1d array, then creates a dictionary of how
         often a positive number appears in the data and displays that value.
         ie, [(1203,3)] = integer 1203 appeared 3 times in data.
         Args:
            data: data to be added to array.
        Returns:
            List of occurrences [(integer, number of occurrences), ...]
        """

        unique_dict = {}
        flattened = np.hstack(data)
        for item in range(len(flattened)):
            if flattened[item] > 0:
                if flattened[item] in unique_dict:
                    unique_dict[flattened[item]] += 1
                else:
                    unique_dict[flattened[item]] = 1

        return unique_dict.items()

    def vectorized_flatten(self, data):
        """Display occurrences of positive numbers using vectorization.
         Flattens down data into a 1d array, then creates a dictionary of how
         often a positive number appears in the data and displays that value.
         ie, [(1203,3)] = integer 1203 appeared 3 times in data.
         Args:
            data: data to be added to array.
        Returns:
            List of occurrences [(integer, number of occurrences), ...]
        """

        x = np.sort(data.flatten())
        unique, counts = np.unique(x[np.searchsorted(x, 1):], return_counts=True)

        return list(zip(unique, counts))


def return_your_name():
    # return your name
    return "Lasya Gandham"
