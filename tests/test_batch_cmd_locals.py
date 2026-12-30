"""Regression for #59: on_batch_process_cmd must define uid/gid/pdf_extracted_urls."""

import ast
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class BatchCmdLocalsTest(unittest.TestCase):
    def test_on_batch_process_cmd_defines_uid_gid_and_pdf_urls(self):
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8-sig"))
        func = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.AsyncFunctionDef, ast.FunctionDef)) and item.name == "on_batch_process_cmd":
                        func = item
                        break
        self.assertIsNotNone(func, "on_batch_process_cmd not found")

        assigned = set()
        used_before_assign = []

        class Visitor(ast.NodeVisitor):
            def visit_Assign(self, node):
                for t in node.targets:
                    for name in _names(t):
                        assigned.add(name)
                self.generic_visit(node)

            def visit_AnnAssign(self, node):
                for name in _names(node.target):
                    assigned.add(name)
                self.generic_visit(node)

            def visit_Name(self, node):
                if isinstance(node.ctx, ast.Load) and node.id in {"uid", "gid", "pdf_extracted_urls"}:
                    if node.id not in assigned:
                        used_before_assign.append((node.id, node.lineno))
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node):
                # do not recurse into nested defs with fresh scope tracking beyond this function
                if node is func:
                    self.generic_visit(node)

            def visit_FunctionDef(self, node):
                if node is func:
                    self.generic_visit(node)

        def _names(target):
            if isinstance(target, ast.Name):
                yield target.id
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    yield from _names(elt)

        Visitor().visit(func)
        self.assertEqual(used_before_assign, [], f"used before assign: {used_before_assign}")
        self.assertIn("uid", assigned)
        self.assertIn("gid", assigned)
        self.assertIn("pdf_extracted_urls", assigned)


if __name__ == "__main__":
    unittest.main()
