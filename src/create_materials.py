"""Generate original, redistributable demonstration course materials."""
import csv
from docx import Document
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from .config import DATA_DIR, COURSES

MATERIALS = {
    "data_mining": {
        "lecture": [
            ("Knowledge discovery", "Knowledge discovery from data (KDD) includes cleaning, integration, selection, transformation, data mining, pattern evaluation and knowledge presentation. Data mining is the discovery of useful patterns, not simply storing data."),
            ("Data warehouses", "A data warehouse is subject-oriented, integrated, time-variant and nonvolatile. OLTP supports frequent operational transactions; OLAP supports multidimensional analytical queries. A star schema connects a central fact table to dimension tables."),
            ("OLAP operations", "Roll-up aggregates information along a hierarchy, such as daily sales into monthly totals. Drill-down moves to greater detail. Slice selects a single dimension value; dice selects a subcube across dimensions."),
            ("Evaluation", "Classification predicts discrete labels. Regression predicts numerical values. A confusion matrix reports true positives, false positives, true negatives and false negatives. Accuracy is the fraction of correct predictions."),
        ],
        "rows": [
            ("K-means", "Unsupervised", "Partitions numeric points into k clusters using centroid distances"),
            ("Decision tree", "Supervised", "Splits features into branches to predict a target"),
            ("Apriori", "Association mining", "Finds frequent itemsets and association rules"),
            ("DBSCAN", "Unsupervised", "Groups dense regions and identifies noise without requiring k"),
        ],
        "notes": [
            "ETL stands for extract, transform and load. Extraction collects source data, transformation cleans and standardizes it, and loading writes it into a destination.",
            "A data lake stores raw or processed data in diverse formats, whereas a warehouse organizes data for analytical queries.",
            "Precision measures TP/(TP+FP); recall measures TP/(TP+FN). F1 is the harmonic mean of precision and recall.",
            "Missing values may be imputed or removed depending on their cause. Fit preprocessing on training data only to avoid leakage.",
        ],
        "glossary": "Support: proportion of transactions containing an itemset.\nConfidence: proportion of transactions containing A that also contain B.\nLift: confidence divided by the baseline frequency of B.\nOutlier: an observation unusually different from others.\n",
        "columns": ("Algorithm", "Learning category", "Description"),
    },
    "robotics": {
        "lecture": [
            ("ROS 2 architecture", "A ROS 2 node is a process or logical participant that performs a task. Nodes exchange asynchronous messages using topics. Publishers send messages and subscribers receive them; both use compatible message types and quality-of-service settings."),
            ("Services and actions", "Services implement request-response communication for short operations. Actions support long-running goals, progress feedback, results and cancellation."),
            ("Transforms and sensors", "A coordinate frame describes position and orientation relative to a reference. tf2 maintains relationships between frames over time. An IMU measures acceleration and angular velocity; a lidar measures ranges."),
            ("Control", "Feedback control compares a target with a measured state. A proportional controller uses the current error; integral control accumulates error; derivative control responds to the rate of change."),
        ],
        "rows": [
            ("ros2 topic list", "Topics", "List available topics"),
            ("ros2 topic echo /chatter", "Topics", "Display received messages"),
            ("ros2 node list", "Nodes", "List running nodes"),
            ("ros2 pkg create --build-type ament_python demo", "Packages", "Create a Python package named demo"),
            ("colcon build", "Build", "Build packages in a workspace"),
        ],
        "notes": [
            "A Python ROS 2 publisher uses rclpy, creates a node and a publisher, then publishes messages on a timer. std_msgs/msg/String represents a simple string message.",
            "get_logger().info() writes an informational log message. rclpy.shutdown() shuts down the ROS client context. In C++, RCLCPP_INFO logs an informational message.",
            "After building a workspace on Linux, source install/setup.bash makes its packages available in the terminal. On Windows, use the appropriate setup script for the shell.",
            "Odometry estimates motion over time and may drift. Sensor fusion combines measurements to improve state estimation.",
        ],
        "glossary": "Actuator: device that converts a command into physical motion.\nEncoder: sensor measuring rotation or displacement.\nQoS: communication policies such as reliability and history depth.\nURDF: Unified Robot Description Format.\n",
        "columns": ("Command", "Category", "Purpose"),
    },
    "artificial_intelligence": {
        "lecture": [
            ("Learning paradigms", "Supervised learning trains with labeled examples; unsupervised learning finds patterns without labels. Reinforcement learning learns decisions from rewards obtained through interaction."),
            ("Neural networks", "A neural network combines layers of weighted transformations and nonlinear activations. Backpropagation computes gradients of a loss; an optimizer updates parameters to reduce that loss."),
            ("Generalization", "Overfitting occurs when a model fits training-specific patterns and performs poorly on new data. Regularization, early stopping and suitable validation can reduce overfitting."),
            ("Language models", "A language model predicts tokens based on context. Retrieval-augmented generation (RAG) retrieves relevant external material and supplies it to a language model. Embeddings represent meaning using numeric vectors."),
        ],
        "rows": [
            ("Linear regression", "Numeric prediction", "Predict a continuous value"),
            ("Logistic regression", "Classification", "Estimate class probability"),
            ("CNN", "Image processing", "Learn spatial features using convolution"),
            ("Transformer", "Sequence modeling", "Use attention to gather contextual information"),
        ],
        "notes": [
            "A training set fits model parameters. A validation set helps select hyperparameters; a held-out test set estimates final generalization.",
            "Gradient descent adjusts parameters in the direction opposite the loss gradient. The learning rate determines step size.",
            "Precision and recall capture different types of classification error. Inspect class imbalance before interpreting accuracy.",
            "An embedding model maps input into a vector space. Cosine similarity measures the angle between vectors, and a vector index retrieves nearby representations.",
        ],
        "glossary": "Token: a unit of text processed by a language model.\nEpoch: one pass through a training dataset.\nLoss: numerical penalty measuring prediction error.\nHyperparameter: setting chosen outside direct parameter training.\n",
        "columns": ("Model", "Task", "Description"),
    },
}


def main():
    styles = getSampleStyleSheet()
    for key, content in MATERIALS.items():
        folder = DATA_DIR / key
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / name for name in ("lecture.pdf", "reference.csv", "study_notes.docx", "glossary.txt")]
        if any(p.exists() for p in paths):
            raise FileExistsError(f"Refusing to overwrite existing materials in {folder}")
        story = [Paragraph(COURSES[key], styles["Title"]),
                 Paragraph("Original demonstration course material", styles["Normal"])]
        for heading, body in content["lecture"]:
            story += [Spacer(1, 12), Paragraph(heading, styles["Heading2"]),
                      Paragraph(body, styles["BodyText"])]
        SimpleDocTemplate(str(paths[0])).build(story)
        with paths[1].open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(content["columns"])
            writer.writerows(content["rows"])
        word = Document()
        word.add_heading(COURSES[key] + " — Study notes", 0)
        for note in content["notes"]:
            word.add_paragraph(note)
        word.save(paths[2])
        paths[3].write_text(content["glossary"], encoding="utf-8")
    print("Created 12 original course documents.")


if __name__ == "__main__":
    main()
