import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader
from tests.benchmarks.benchmark_utils import plot_line_results


class HippoRAGLoader(DataLoader):
    def post_process(self, batch):
        return [re.sub(r"[^a-zA-Z0-9 '-,.]", "", b) for b in batch["question"]]


dataloader = HippoRAGLoader(
    dataset_name="sentence-transformers/eli5",
    split="train[:70000]",
    seed=42,
    trust_remote_code=True,
    default_batch=1,
)


def sub(text):
    return re.sub(r"[^a-zA-Z0-9 '-,.]", "", text)


passages = [
    str(sub(passage))
    for passage in [
        "Professor Thomas at Stanford University is a neuroscientist studying Alzheimer's disease.",
        "Alzheimer's disease is a neurodegenerative condition affecting millions worldwide.",
        "The World Cup is a global soccer competition held every four years.",
        "The 2026 World Cup will be hosted by the United States, Canada, and Mexico.",
        "Stanford University is located in California.",
        "California is known for its notable stadiums, including the Los Angeles Stadium and others.",
        "Los Angeles Stadium will host FIFA World Cup 2026 fixtures, featuring group stage and knockout matches.",
        "Recent developments in artificial intelligence are revolutionizing industries from healthcare to finance.",
        "Space exploration has reached new heights with missions to Mars and beyond, opening up the universe for study.",
        "Renewable energy sources such as solar and wind power are increasingly vital in combating climate change.",
        "The global economy is interconnected, with markets reacting to political changes and technological advancements.",
        "The evolution of cinema has transformed storytelling, with innovations from silent films to modern blockbusters.",
        "Climate change presents significant challenges worldwide, affecting weather patterns, sea levels, and ecosystems.",
        "Breakthroughs in medical technology and research are improving treatments and patient outcomes globally.",
        "Preserving cultural heritage is essential for understanding our history and fostering community identity.",
        "Quantum computing leverages quantum-mechanical phenomena such as superposition and entanglement to perform computations, potentially solving problems beyond the reach of classical computers.",
        "Virtual reality is transforming education by providing immersive, interactive learning experiences that can simulate real-world scenarios.",
        "Sustainable agriculture practices are being increasingly adopted worldwide to boost food security while reducing environmental impacts.",
        "With the rise in cyber threats, cybersecurity measures are evolving rapidly, impacting both public and private sectors.",
        "The global space economy is expanding with advancements in satellite technology, space tourism, and interplanetary research, opening new frontiers for economic growth.",
    ]
]

batch_sizes = [1, 2, 4, 8, 16]

if __name__ == "__main__":
    hr_execution_time = [2.3379917219281197, 5.853584621101618, 7.682729072868824, 13.319840878248215, 34.213359855115414]
    replicated_hr_execution_time = [0.48594512790441513, 0.846915103495121, 1.5945128910243511, 2.918872158974409, 6.308748595416546]
    orchestrated_hr_execution_time = [1.9684533067047596, 1.7617812901735306, 2.3971696384251118, 3.448698401451111, 6.0129916824400425]

    plot_line_results(
        title="HippoRAG Execution Time Comparsion",
        x_values=batch_sizes,
        series_list=[
            {"label": "HippoRAG", "values": hr_execution_time},
            {"label": "Replicated HippoRAG", "values": replicated_hr_execution_time},
            {
                "label": "Orchestrated Replicated HippoRAG (RAGOO)",
                "values": orchestrated_hr_execution_time,
            },
        ],
        x_label="Batch Size",
        y_label="Execution Time (seconds)",
        filename="HippoRAG_Execution_Time_Comparison.png",
    )
