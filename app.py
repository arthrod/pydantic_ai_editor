from dotenv import load_dotenv
import dspy  # type: ignore[import]
import os

load_dotenv()

# モデルの初期化
dspy.settings.configure(lm=dspy.LM("openai/gpt-4o-mini", api_key=os.environ.get("OPENAI_API_KEY")))

# --- 各種モジュール ---


class AcademicPerspectiveModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.reviewer = dspy.Predict(
            input="synopsis",
            output="result",
            instructions="SFあらすじを民俗学者／社会学者の視点から構成や含意の精度を高めてください。",
        )

    def forward(self, synopsis):
        return self.reviewer(synopsis=synopsis).result


class EditorialImprovementModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.editor = dspy.Predict(
            input="synopsis",
            output="result",
            instructions="あらすじを編集者の視点で分量を抑え、洗練してください。",
        )

    def forward(self, synopsis):
        return self.editor(synopsis=synopsis).result


class AuthorEmotionModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.author = dspy.Predict(
            input="synopsis",
            output="result",
            instructions="感情の動線を強めて、読者の共感を引き出すあらすじにしてください。",
        )

    def forward(self, synopsis):
        return self.author(synopsis=synopsis).result


# --- スーパーバイザー：LLMによるモジュール選択と打ち切り判断 ---
class IntelligentSupervisor:
    def __init__(self):
        self.academic = AcademicPerspectiveModule()
        self.editorial = EditorialImprovementModule()
        self.author = AuthorEmotionModule()
        self.decider = dspy.Predict(
            input="synopsis",
            output="decision",
            instructions=(
                "以下のSFあらすじに対して、次に適用すべき改善視点を判断してください。\n"
                "次の役割から1つ選んでください：\n"
                "- academic: 社会構造や文化的文脈の精緻化を行う視点\n"
                "- editorial: 文量調整や文体整形を行う視点\n"
                "- author: 感情動線を強調して読者の共感を促す視点\n"
                "- stop: すでに十分でこれ以上改善の必要がないと判断した場合\n"
                "上記のうち1つを正確に返してください。"
            ),
        )

    def refine(self, synopsis, max_turns=5):
        current = synopsis
        for _ in range(max_turns):
            decision = self.decider(synopsis=current).decision.strip().lower()
            if decision == "stop":
                break
            elif decision == "academic":
                current = self.academic.forward(current)
            elif decision == "editorial":
                current = self.editorial.forward(current)
            elif decision == "author":
                current = self.author.forward(current)
            else:
                break
        return current


# テスト
if __name__ == "__main__":
    input_synopsis = (
        "西暦2134年、気候崩壊後の地球では、人類の生存圏は赤道直下のドーム都市に限られていた。"
        "若き民俗学者ナオは、辺境に残された“語り部”の村を調査する中で、"
        "人類文明の存続を揺るがす神話的記録と遭遇する。"
    )
    supervisor = IntelligentSupervisor()
    output = supervisor.refine(input_synopsis)
    print("--- Refined Synopsis ---")
    print(output)
