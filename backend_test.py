#!/usr/bin/env python3
"""
EvoSmart LPR v75.0 Backend API Test Suite
==========================================
Tests all backend endpoints as requested in the review.
"""

import requests
import json
import sys
from datetime import datetime

class EvoSmartAPITester:
    def __init__(self, base_url="http://localhost:8001"):
        self.base_url = base_url
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details="", expected_status=200, actual_status=None):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            status = "✅ PASS"
        else:
            status = "❌ FAIL"
        
        result = {
            "test_name": name,
            "status": status,
            "success": success,
            "details": details,
            "expected_status": expected_status,
            "actual_status": actual_status
        }
        self.test_results.append(result)
        print(f"{status} - {name}")
        if details:
            print(f"    Details: {details}")

    def test_api_endpoint(self, name, method, endpoint, expected_status=200, data=None, headers=None):
        """Test a single API endpoint"""
        url = f"{self.base_url}/{endpoint}"
        if headers is None:
            headers = {'Content-Type': 'application/json'}

        try:
            if method == 'GET':
                response = requests.get(url, headers=headers, timeout=10)
            elif method == 'POST':
                response = requests.post(url, json=data, headers=headers, timeout=10)
            elif method == 'HEAD':
                response = requests.head(url, headers=headers, timeout=10)
            else:
                self.log_test(name, False, f"Unsupported method: {method}")
                return None

            success = response.status_code == expected_status
            details = f"Status: {response.status_code}"
            
            if success and response.status_code == 200:
                try:
                    json_data = response.json()
                    details += f", Response keys: {list(json_data.keys()) if isinstance(json_data, dict) else 'Array/Other'}"
                except:
                    details += ", Non-JSON response"
            
            self.log_test(name, success, details, expected_status, response.status_code)
            return response if success else None

        except requests.exceptions.RequestException as e:
            self.log_test(name, False, f"Request failed: {str(e)}")
            return None

    def test_settings_api(self):
        """Test Settings API endpoints"""
        print("\n🔧 Testing Settings API...")
        
        # 1. Get current settings
        response = self.test_api_endpoint("Get Settings", "GET", "api/settings")
        if response:
            settings = response.json()
            print(f"    Current OCR Engine: {settings.get('ocr_engine', 'unknown')}")
            print(f"    Performance Mode: {settings.get('mode', 'unknown')}")
        
        # 2. Test OCR Engine switching to PaddleOCR
        paddle_data = {
            "quota_enabled": False,
            "quota_limit": 2,
            "gate_trigger_enabled": True,
            "tabela_display_time": 10,
            "tabela_refresh_rate": 500,
            "ocr_engine": "paddleocr"
        }
        self.test_api_endpoint("Switch to PaddleOCR", "POST", "api/settings/quota", 200, paddle_data)
        
        # 3. Verify OCR engine changed
        response = self.test_api_endpoint("Verify PaddleOCR Switch", "GET", "api/settings")
        if response:
            settings = response.json()
            if settings.get('ocr_engine') == 'paddleocr':
                self.log_test("OCR Engine Verification", True, "Successfully switched to PaddleOCR")
            else:
                self.log_test("OCR Engine Verification", False, f"Expected paddleocr, got {settings.get('ocr_engine')}")
        
        # 4. Switch back to EasyOCR
        easy_data = {
            "quota_enabled": False,
            "quota_limit": 2,
            "gate_trigger_enabled": True,
            "tabela_display_time": 10,
            "tabela_refresh_rate": 500,
            "ocr_engine": "easyocr"
        }
        self.test_api_endpoint("Switch to EasyOCR", "POST", "api/settings/quota", 200, easy_data)
        
        # 5. Verify switch back
        response = self.test_api_endpoint("Verify EasyOCR Switch", "GET", "api/settings")
        if response:
            settings = response.json()
            if settings.get('ocr_engine') == 'easyocr':
                self.log_test("OCR Engine Reset Verification", True, "Successfully switched back to EasyOCR")
            else:
                self.log_test("OCR Engine Reset Verification", False, f"Expected easyocr, got {settings.get('ocr_engine')}")

    def test_residents_api(self):
        """Test Residents API"""
        print("\n👥 Testing Residents API...")
        self.test_api_endpoint("Get Residents List", "GET", "api/residents")

    def test_export_api(self):
        """Test Export API"""
        print("\n📄 Testing Export API...")
        
        # Test export template (HEAD request to check if file exists)
        self.test_api_endpoint("Export Template HEAD", "HEAD", "api/export/template")
        
        # Test actual template download
        response = self.test_api_endpoint("Export Template Download", "GET", "api/export/template")
        if response:
            content_type = response.headers.get('content-type', '')
            if 'spreadsheet' in content_type or 'excel' in content_type:
                self.log_test("Template Content Type", True, f"Correct Excel content-type: {content_type}")
            else:
                self.log_test("Template Content Type", False, f"Unexpected content-type: {content_type}")

    def test_additional_endpoints(self):
        """Test additional important endpoints"""
        print("\n🔍 Testing Additional Endpoints...")
        
        # Test sites
        self.test_api_endpoint("Get Sites", "GET", "api/sites")
        
        # Test gates
        self.test_api_endpoint("Get Gates", "GET", "api/gates")
        
        # Test cameras
        self.test_api_endpoint("Get Cameras", "GET", "api/cameras")
        
        # Test history
        self.test_api_endpoint("Get History", "GET", "api/history")
        
        # Test tabela settings
        self.test_api_endpoint("Get Tabela Settings", "GET", "api/tabela/settings")

    def run_all_tests(self):
        """Run all test suites"""
        print("🚀 Starting EvoSmart LPR v75.0 Backend API Tests")
        print(f"📡 Testing against: {self.base_url}")
        print("=" * 60)
        
        # Run test suites
        self.test_settings_api()
        self.test_residents_api()
        self.test_export_api()
        self.test_additional_endpoints()
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        print(f"Total Tests: {self.tests_run}")
        print(f"Passed: {self.tests_passed}")
        print(f"Failed: {self.tests_run - self.tests_passed}")
        print(f"Success Rate: {(self.tests_passed/self.tests_run*100):.1f}%")
        
        # Print failed tests
        failed_tests = [t for t in self.test_results if not t['success']]
        if failed_tests:
            print("\n❌ FAILED TESTS:")
            for test in failed_tests:
                print(f"  - {test['test_name']}: {test['details']}")
        
        return self.tests_passed == self.tests_run

def main():
    """Main test execution"""
    tester = EvoSmartAPITester()
    success = tester.run_all_tests()
    
    # Generate JSON report
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_tests": tester.tests_run,
        "passed_tests": tester.tests_passed,
        "failed_tests": tester.tests_run - tester.tests_passed,
        "success_rate": round(tester.tests_passed/tester.tests_run*100, 1) if tester.tests_run > 0 else 0,
        "test_results": tester.test_results
    }
    
    print(f"\n📋 JSON Report:")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())