#pragma once

// Adapted from Goranci, Jiang, Kiss, Szilagyi and Yang,
// "Fully Dynamic Algorithms for Chamfer Distance" (NeurIPS 2025).

#include <memory>
#include <utility>
#include <algorithm>
#include <cstdint>

class BBTNode {
 public:
  std::pair<int, int> node_id;  // Quadtree node's unique ID
  double weight;
  double subtree_weight_sum;
  int32_t hst_index;  // index into QuadTree::nodes_
  std::shared_ptr<BBTNode> left, right;
  int height;

  BBTNode(std::pair<int, int> id, double w, int32_t hst)
      : node_id(id),
        weight(w),
        subtree_weight_sum(w),
        hst_index(hst),
        left(nullptr),
        right(nullptr),
        height(1) {}
};

class AVLTree {
 public:
  std::shared_ptr<BBTNode> root;
  AVLTree() : root(nullptr) {}

  void insert(std::pair<int, int> id, double weight, int32_t hst_index);
  void remove(std::pair<int, int> id, double weight);
  std::shared_ptr<BBTNode> sample(double random_weight) const;

 private:
  int getHeight(const std::shared_ptr<BBTNode>& node);
  int getBalanceFactor(const std::shared_ptr<BBTNode>& node);
  std::shared_ptr<BBTNode> rightRotate(std::shared_ptr<BBTNode> y) {
    std::shared_ptr<BBTNode> x = y->left;
    std::shared_ptr<BBTNode> T2 = x->right;

    // Perform rotation
    x->right = y;
    y->left = T2;

    // Update heights
    y->height = std::max(getHeight(y->left), getHeight(y->right)) + 1;
    x->height = std::max(getHeight(x->left), getHeight(x->right)) + 1;

    // Update subtree weights
    y->subtree_weight_sum = y->weight;
    if (y->left) y->subtree_weight_sum += y->left->subtree_weight_sum;
    if (y->right) y->subtree_weight_sum += y->right->subtree_weight_sum;

    x->subtree_weight_sum = x->weight;
    if (x->left) x->subtree_weight_sum += x->left->subtree_weight_sum;
    if (x->right) x->subtree_weight_sum += x->right->subtree_weight_sum;

    return x;
  }

  std::shared_ptr<BBTNode> leftRotate(std::shared_ptr<BBTNode> x) {
    std::shared_ptr<BBTNode> y = x->right;
    std::shared_ptr<BBTNode> T2 = y->left;

    // Perform rotation
    y->left = x;
    x->right = T2;

    // Update heights
    x->height = std::max(getHeight(x->left), getHeight(x->right)) + 1;
    y->height = std::max(getHeight(y->left), getHeight(y->right)) + 1;

    // Update subtree weights
    x->subtree_weight_sum = x->weight;
    if (x->left) x->subtree_weight_sum += x->left->subtree_weight_sum;
    if (x->right) x->subtree_weight_sum += x->right->subtree_weight_sum;

    y->subtree_weight_sum = y->weight;
    if (y->left) y->subtree_weight_sum += y->left->subtree_weight_sum;
    if (y->right) y->subtree_weight_sum += y->right->subtree_weight_sum;

    return y;
  }

  bool isLess(double w1, const std::pair<int, int>& id1, double w2,
              const std::pair<int, int>& id2) {
    if (w1 < w2) return true;
    if (w1 > w2) return false;
    return id1 < id2;
  };
  bool isGreater(double w1, const std::pair<int, int>& id1, double w2,
                 const std::pair<int, int>& id2) {
    if (w1 > w2) return true;
    if (w1 < w2) return false;
    return id1 > id2;
  };

  std::shared_ptr<BBTNode> insertNode(std::shared_ptr<BBTNode>& node, const std::pair<int, int>& id,
                                      double weight, int32_t hst_index) {
    if (!node) return std::make_shared<BBTNode>(id, weight, hst_index);

    if (isLess(weight, id, node->weight, node->node_id)) {
      node->left = insertNode(node->left, id, weight, hst_index);
    } else if (isGreater(weight, id, node->weight, node->node_id)) {
      node->right = insertNode(node->right, id, weight, hst_index);
    } else {
      return node;
    }

    node->height = 1 + std::max(getHeight(node->left), getHeight(node->right));
    node->subtree_weight_sum = node->weight;
    if (node->left) node->subtree_weight_sum += node->left->subtree_weight_sum;
    if (node->right) node->subtree_weight_sum += node->right->subtree_weight_sum;

    int balance = getBalanceFactor(node);

    // LL
    if (balance > 1 && isLess(weight, id, node->left->weight, node->left->node_id)) {
      return rightRotate(node);
    }
    // RR
    if (balance < -1 && isGreater(weight, id, node->right->weight, node->right->node_id)) {
      return leftRotate(node);
    }
    // LR
    if (balance > 1 && isGreater(weight, id, node->left->weight, node->left->node_id)) {
      node->left = leftRotate(node->left);
      return rightRotate(node);
    }
    // RL
    if (balance < -1 && isLess(weight, id, node->right->weight, node->right->node_id)) {
      node->right = rightRotate(node->right);
      return leftRotate(node);
    }

    return node;
  }

  std::shared_ptr<BBTNode> deleteNode(std::shared_ptr<BBTNode>& node, std::pair<int, int> id,
                                      double weight) {
    if (!node || weight <= 1e-4) return node;

    if (isLess(weight, id, node->weight, node->node_id)) {
      node->left = deleteNode(node->left, id, weight);
    } else if (isGreater(weight, id, node->weight, node->node_id)) {
      node->right = deleteNode(node->right, id, weight);
    } else {
      if (!node->left || !node->right) {
        return node->left ? node->left : node->right;
      } else {
        std::shared_ptr<BBTNode> temp = minValueNode(node->right);
        node->node_id = temp->node_id;
        node->weight = temp->weight;
        node->hst_index = temp->hst_index;
        node->right = deleteNode(node->right, temp->node_id, temp->weight);
      }
    }

    node->height = 1 + std::max(getHeight(node->left), getHeight(node->right));
    node->subtree_weight_sum = node->weight;
    if (node->left) node->subtree_weight_sum += node->left->subtree_weight_sum;
    if (node->right) node->subtree_weight_sum += node->right->subtree_weight_sum;

    int balance = getBalanceFactor(node);
    // LL
    if (balance > 1 && getBalanceFactor(node->left) >= 0) {
      return rightRotate(node);
    }
    // LR
    if (balance > 1 && getBalanceFactor(node->left) < 0) {
      node->left = leftRotate(node->left);
      return rightRotate(node);
    }
    // RR
    if (balance < -1 && getBalanceFactor(node->right) <= 0) {
      return leftRotate(node);
    }
    // RL
    if (balance < -1 && getBalanceFactor(node->right) > 0) {
      node->right = rightRotate(node->right);
      return leftRotate(node);
    }

    return node;
  }

  std::shared_ptr<BBTNode> minValueNode(std::shared_ptr<BBTNode> node) {
    std::shared_ptr<BBTNode> current = node;
    while (current->left) {
      current = current->left;
    }
    return current;
  }
};
