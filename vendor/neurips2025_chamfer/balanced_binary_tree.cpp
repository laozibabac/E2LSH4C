#include "balanced_binary_tree.h"

using namespace std;

int AVLTree::getHeight(const shared_ptr<BBTNode>& node) { return node ? node->height : 0; }

// Get the balance factor of a node
int AVLTree::getBalanceFactor(const shared_ptr<BBTNode>& node) {
  return node ? getHeight(node->left) - getHeight(node->right) : 0;
}

// Insert a node with the given ID and weight
void AVLTree::insert(pair<int, int> id, double weight, int32_t hst_index) {
  if (weight > 1e-4) root = insertNode(root, id, weight, hst_index);
}

// Remove a node with the given ID
void AVLTree::remove(pair<int, int> id, double weight) { root = deleteNode(root, id, weight); }

std::shared_ptr<BBTNode> AVLTree::sample(double random_weight) const {
  if (!root || random_weight <= 0) return nullptr;

  std::shared_ptr<BBTNode> current = root;

  while (current) {
    double left_sum = current->left ? current->left->subtree_weight_sum : 0.0;

    if (random_weight < left_sum) {
      current = current->left;
    } else if (random_weight <= left_sum + current->weight) {
      return current;
    } else {
      random_weight -= (left_sum + current->weight);
      current = current->right;
    }
  }

  return nullptr;
}
