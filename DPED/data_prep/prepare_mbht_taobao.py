import argparse
import hashlib
import shutil
import argparse
import hashlib
import shutil
from pathlib import Path


EXPECTED_HEADER = (
    "session_id:token\t"
    "item_id_list:token_seq\t"
    "item_type_list:token_seq\t"
    "item_id:token"
)


def check_header(file_path):
    """检查输入文件格式是否正确。"""
    with file_path.open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n")

    if header != EXPECTED_HEADER:
        raise ValueError(
            f"Unexpected header in {file_path}\n"
            f"Expected: {EXPECTED_HEADER}\n"
            f"Found:    {header}"
        )


def split_test(input_test, valid_file, test_file):
    """
    将原始 MBHT test 按 session_id 稳定划分为 valid/test。
    使用哈希保证每次运行结果完全一致。
    """

    valid_count = 0
    test_count = 0

    with input_test.open("r", encoding="utf-8") as fin, \
            valid_file.open("w", encoding="utf-8") as fvalid, \
            test_file.open("w", encoding="utf-8") as ftest:

        header = fin.readline()

        # 原样保留表头
        fvalid.write(header)
        ftest.write(header)

        for line in fin:

            if not line.strip():
                continue

            session_id = line.split("\t", 1)[0]

            # 稳定哈希
            hash_value = int(
                hashlib.md5(session_id.encode("utf-8")).hexdigest(),
                16
            )

            # 大约 50% valid / 50% test
            if hash_value % 2 == 0:
                fvalid.write(line)
                valid_count += 1
            else:
                ftest.write(line)
                test_count += 1

    print(f"Valid samples: {valid_count}")
    print(f"Test samples:  {test_count}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="Directory containing tmall_beh.train.inter and tmall_beh.test.inter"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output directory"
    )

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    input_train = input_dir / "tmall_beh.train.inter"
    input_test = input_dir / "tmall_beh.test.inter"

    if not input_train.exists():
        raise FileNotFoundError(input_train)

    if not input_test.exists():
        raise FileNotFoundError(input_test)

    check_header(input_train)
    check_header(input_test)

    output_dir.mkdir(parents=True, exist_ok=True)

    output_train = output_dir / "mbht_taobao.train.inter"
    output_valid = output_dir / "mbht_taobao.valid.inter"
    output_test = output_dir / "mbht_taobao.test.inter"

    # 原始 train 完整复制，不做任何修改
    shutil.copy2(input_train, output_train)

    # 原始 test 划分为 valid + test
    split_test(
        input_test,
        output_valid,
        output_test
    )

    print(f"Train copied to: {output_train}")
    print(f"Valid saved to:  {output_valid}")
    print(f"Test saved to:   {output_test}")
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
